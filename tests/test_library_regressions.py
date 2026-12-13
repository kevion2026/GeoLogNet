"""Boundary cases found during the local library audit (no research checkpoints)."""

import os
import re
import shutil
import tempfile
import warnings
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from geolognet import (GenerationConfig, GeoLogNetForCausalLM, GeoLogNetGenerator,
                       HierarchicalMemory, TwoHopRetriever, generate)
from geolognet.generation_geolognet import _Streamer
from tests.test_geolognet_library import build, small


class CausalBoundaryTest(unittest.TestCase):
    def test_saturated_candidate_pool_keeps_the_prompt_start(self):
        from geolognet.modeling_geolognet import SparseCandidatePool
        for size in (2, 8, 32):
            pool = SparseCandidatePool(small(pool_size=size))
            for position in (40, 100, 255):
                row = pool.build(position)
                self.assertEqual(len(row), size)
                self.assertIn(0, row)
                valid = [index for index in row if index >= 0]
                self.assertEqual(len(valid), len(set(valid)))

    def test_extending_a_prefix_cannot_change_its_logits(self):
        model = build(leaf_tokens=4)
        ids = torch.tensor([[5, 7, 9, 11, 13, 15, 17, 19, 21]])
        with torch.inference_mode():
            full = model(ids).logits
            for length in (1, 3, 4, 5, 8):
                prefix = model(ids[:, :length]).logits
                torch.testing.assert_close(prefix, full[:, :length], atol=2e-6, rtol=1e-5)

    def test_short_prefill_matches_full_across_commits(self):
        for layout in ("independent", "shared", "lowrank"):
            model = build(leaf_tokens=4, expert_layout=layout)
            ids = torch.tensor([[5, 7, 9, 11, 13, 15, 17, 19, 21, 23]])
            cached = model.prefill(ids[:, :2], idea_index=2)
            with torch.inference_mode():
                for position in range(2, ids.shape[1]):
                    cached = model.decode_step(ids[:, position:position + 1], cached.cache)
                    full = model(ids[:, :position + 1], idea_index=2)
                    torch.testing.assert_close(cached.logits[:, -1], full.logits[:, -1],
                                               atol=2e-6, rtol=1e-5)

    def test_masked_content_never_changes_later_valid_predictions(self):
        model = build(leaf_tokens=4)
        ids = torch.tensor([[5, 7, 9, 11, 13, 15]])
        for mask in (torch.tensor([[0, 0, 1, 1, 1, 1]]),
                     torch.tensor([[1, 0, 1, 1, 1, 1]])):
            altered = ids.masked_fill(~mask.bool(), 100)
            with torch.inference_mode():
                a = model(ids, attention_mask=mask).logits
                b = model(altered, attention_mask=mask).logits
            torch.testing.assert_close(a[mask.bool()], b[mask.bool()], atol=1e-6, rtol=0)

    def test_explicit_mask_survives_incremental_decode(self):
        model = build(leaf_tokens=4)
        # A non-pad id explicitly masked out, followed by a pad id explicitly included.
        ids = torch.tensor([[5, 7, 9, 0, 13, 15]])
        mask = torch.tensor([[1, 0, 1, 1, 1, 1]])
        cached = model.prefill(ids[:, :2], attention_mask=mask[:, :2], idea_index=2)
        with torch.inference_mode():
            for position in range(2, ids.shape[1]):
                cached = model.decode_step(ids[:, position:position + 1], cached.cache,
                                            attention_mask=mask[:, position:position + 1])
                full = model(ids[:, :position + 1], attention_mask=mask[:, :position + 1],
                             idea_index=2)
                torch.testing.assert_close(cached.logits[:, -1], full.logits[:, -1],
                                           atol=2e-6, rtol=1e-5)

    def test_paragraph_clock_preserves_history_in_cache(self):
        model = build(leaf_tokens=4)
        ids = torch.tensor([[5, 7, 9, 11, 13, 15, 17]])
        boundaries = torch.tensor([[0, 1, 0, 0, 1, 0, 0]])
        cached = model.prefill(ids[:, :3], boundaries=boundaries[:, :3], idea_index=2)
        with torch.inference_mode():
            for position in range(3, ids.shape[1]):
                cached = model.decode_step(ids[:, position:position + 1], cached.cache,
                                            boundaries=boundaries[:, position:position + 1])
                full = model(ids[:, :position + 1], boundaries=boundaries[:, :position + 1],
                             idea_index=2)
                torch.testing.assert_close(cached.stop_probability[:, -1],
                                           full.stop_probability[:, -1], atol=1e-7, rtol=0)
                self.assertEqual(int(cached.cache.boundary_count.item()),
                                 int(boundaries[:, :position + 1].sum()))
                latest = int(boundaries[0, :position + 1].nonzero()[-1])
                self.assertAlmostEqual(float(cached.cache.last_boundary.item()), latest)


class TrainingAndContractTest(unittest.TestCase):
    def test_empty_supervision_has_finite_zero_loss_and_zero_gradients(self):
        model = build()
        for length in (1, 8):
            with self.subTest(length=length):
                model.zero_grad(set_to_none=True)
                ids = torch.arange(5, 5 + length)[None]
                loss = model(ids, labels=torch.full_like(ids, -100)).loss
                self.assertEqual(float(loss.detach()), 0.0)
                loss.backward()
                for name, parameter in model.named_parameters():
                    if parameter.grad is not None:
                        self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                        self.assertEqual(int(torch.count_nonzero(parameter.grad)), 0, name)

    def test_mismatched_labels_fail_with_a_clear_error(self):
        model = build()
        with self.assertRaisesRegex(ValueError, "labels must match"):
            model(torch.tensor([[5, 7, 9]]), labels=torch.tensor([[5, 7]]))

    def test_output_supports_tuple_slices_and_negative_indices(self):
        output = build()(torch.tensor([[5, 7, 9]]))
        self.assertIs(output[:2][0], output.logits)
        self.assertIs(output[-1], output.cache)
        self.assertIs(output[6], output.plan_logits)
        with self.assertRaises(IndexError):
            _ = output[9]

    def test_smallest_supported_vocab_and_context_construct_and_run(self):
        for changes in (dict(vocab_size=2), dict(max_position_embeddings=1),
                        dict(vocab_size=2, max_position_embeddings=1)):
            with self.subTest(changes=changes):
                model = GeoLogNetForCausalLM(small(**changes)).eval()
                output = model(torch.tensor([[1]]), labels=torch.tensor([[1]]))
                self.assertTrue(torch.isfinite(output.logits).all())
                self.assertTrue(torch.isfinite(output.loss))

    def test_invalid_component_sizes_are_rejected_before_construction(self):
        for name in ("max_position_embeddings", "cluster_width", "expert_rank",
                     "reasoning_rounds", "reasoning_fan_out", "retrieval_read_spans"):
            for value in (0, -1):
                with self.subTest(name=name, value=value):
                    with self.assertRaises(ValueError):
                        small(**{name: value})
        for value in (-0.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                small(dropout=value)

    def test_replacing_embeddings_keeps_the_output_tied_and_round_trips(self):
        model = build()
        replacement = torch.nn.Embedding(model.config.vocab_size, model.config.hidden_size)
        model.set_input_embeddings(replacement)
        self.assertIs(model.lm_head.weight, replacement.weight)
        ids = torch.tensor([[5, 7, 9]])
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            model.save_pretrained(folder)
            loaded = GeoLogNetForCausalLM.from_pretrained(folder, strict=True)
        with torch.inference_mode():
            torch.testing.assert_close(model(ids).logits, loaded(ids).logits)
        with self.assertRaises(ValueError):
            model.set_input_embeddings(torch.nn.Embedding(2, 4))

    def test_saving_without_optional_dependency_replaces_stale_weights(self):
        model = build()
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            # Simulate the alternate file from a previous safetensors-enabled save.
            stale = Path(folder) / "model.safetensors"
            stale.write_bytes(b"old checkpoint must not win on load")
            with patch.dict("sys.modules", {"safetensors.torch": None}):
                model.save_pretrained(folder)
            loaded = GeoLogNetForCausalLM.from_pretrained(folder, strict=True)
        # A filesystem may keep the stale entry after a successful-looking unlink (Windows defers the
        # delete while a scanner holds the file), so the guarantee under test is the loaded weights,
        # not the directory listing.
        torch.testing.assert_close(model.embedding.weight, loaded.embedding.weight)

    def test_unavailable_safetensors_writer_is_reported_not_swallowed(self):
        """A missing transitive dependency must announce itself, because it changes the file format.

        `safetensors.torch` fails to import when numpy is missing too, which is the ordinary state of an
        environment built from the CPU torch wheel, and the fallback silently picks the weight file that
        `from_pretrained` will then trust by timestamp.
        """
        model = build()
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            with patch.dict("sys.modules", {"safetensors.torch": None}), self.assertWarnsRegex(
                    RuntimeWarning, "pytorch_model.bin instead of model.safetensors"):
                model.save_pretrained(folder)
            self.assertTrue((Path(folder) / "pytorch_model.bin").is_file())
            self.assertFalse((Path(folder) / "model.safetensors").is_file())

    def test_reading_safetensors_without_a_reader_names_the_missing_module(self):
        model = build()
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                model.save_pretrained(folder)
            reference = Path(folder) / "model.safetensors"
            if not reference.is_file():
                self.skipTest("this environment cannot write safetensors, so there is nothing to read")
            with patch.dict("sys.modules", {"safetensors.torch": None}):
                with self.assertRaisesRegex(ImportError, "safetensors"):
                    GeoLogNetForCausalLM.from_pretrained(folder, strict=True)

    def test_newer_weights_file_wins_when_both_formats_are_present(self):
        # Model B is the abandoned checkpoint, saved in safetensors; model A is the one retrained and
        # written as a .bin while the optional dependency is unavailable.
        old, fresh = build(), build()
        with torch.no_grad():
            old.embedding.weight.fill_(0.75)
            fresh.embedding.weight.fill_(0.25)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as archive:
            old.save_pretrained(archive)
            reference = Path(archive) / "model.safetensors"
            if not reference.is_file():
                self.skipTest("safetensors is unavailable, so there is no alternate format to age")
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
                old.save_pretrained(folder)
                with patch.dict("sys.modules", {"safetensors.torch": None}):
                    fresh.save_pretrained(folder)
                binary = Path(folder) / "pytorch_model.bin"
                self.assertTrue(binary.is_file())
                # The second save drops the other format when the filesystem lets the unlink stick, and
                # that is the normal case. The loader must not depend on which behaviour it got, so the
                # coexistence is manufactured here rather than assumed from a delete that may succeed.
                stale = Path(folder) / "model.safetensors"
                shutil.copyfile(reference, stale)
                # Pin the timestamps explicitly: a save order alone is not enough, and the point of the
                # rule is freshness, not format.
                mtime = binary.stat().st_mtime
                os.utime(stale, (mtime - 3600, mtime - 3600))
                loaded = GeoLogNetForCausalLM.from_pretrained(folder, strict=True)
                self.assertAlmostEqual(float(loaded.embedding.weight.mean()), 0.25, places=5)
                # Inverting which file is newer must invert which weights come back.
                mtime = binary.stat().st_mtime
                os.utime(stale, (mtime + 3600, mtime + 3600))
                loaded = GeoLogNetForCausalLM.from_pretrained(folder, strict=True)
                self.assertAlmostEqual(float(loaded.embedding.weight.mean()), 0.75, places=5)

    def test_half_precision_forward_backward_and_cache_are_finite(self):
        ids = torch.tensor([[5, 7, 9, 11, 13, 15]])
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                model = build(leaf_tokens=4).to(dtype=dtype)
                output = model(ids, labels=ids)
                self.assertTrue(torch.isfinite(output.loss))
                output.loss.backward()
                for name, parameter in model.named_parameters():
                    if parameter.grad is not None:
                        self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                cached = model.prefill(ids[:, :3], idea_index=2)
                for position in range(3, ids.shape[1]):
                    cached = model.decode_step(ids[:, position:position + 1], cached.cache)
                    self.assertTrue(torch.isfinite(cached.logits).all())
                    self.assertEqual(cached.stop_probability.dtype, dtype)

    def test_saturated_half_precision_stop_loss_is_finite(self):
        model = build()
        labels = torch.tensor([[5, 7, 1]])
        for dtype in (torch.float16, torch.bfloat16):
            for value in (0., 1.):
                with self.subTest(dtype=dtype, probability=value):
                    logits = torch.zeros(1, 3, 256, dtype=dtype, requires_grad=True)
                    stop = torch.full((1, 3), value, dtype=dtype, requires_grad=True)
                    loss = model.loss(logits, labels, stop, None)
                    self.assertTrue(torch.isfinite(loss))
                    loss.backward()
                    self.assertTrue(torch.isfinite(stop.grad).all())


class GenerationRegressionTest(unittest.TestCase):
    def test_forced_idea_controls_the_first_token_and_cached_prefix(self):
        model = build(leaf_tokens=4)
        ids = torch.tensor([[5, 7, 9]])
        runner = GeoLogNetGenerator(model)
        seen = []
        original = runner._body_logits

        def capture(logits, sequence, config):
            seen.append(logits.clone())
            return original(logits, sequence, config)

        with patch.object(runner, "_body_logits", side_effect=capture):
            output = runner.generate(ids, GenerationConfig(max_new_tokens=3,
                                     plan_id=3, stop_threshold=2.0))
        self.assertTrue(seen)
        with torch.inference_mode():
            for step, logits in enumerate(seen):
                prefix = output.sequences[:, :ids.shape[1] + step]
                expected = model(prefix, idea_index=3, prompt_length=ids.shape[1]).logits[0, -1]
                torch.testing.assert_close(logits, expected, atol=2e-6, rtol=1e-5)

    def test_budget_one_emits_one_token_without_an_unused_decode(self):
        model = build()
        with patch.object(model, "decode_step", wraps=model.decode_step) as decode:
            out = generate(model, torch.tensor([[5, 7, 9]]), GenerationConfig(
                max_new_tokens=1, plan_id=2, stop_threshold=2.0))
        self.assertEqual(out.new_tokens, 1)
        decode.assert_not_called()

    def test_eos_is_available_when_it_shares_bos_or_padding_id(self):
        model = build(eos_token_id=0, stop_head=False)
        runner = GeoLogNetGenerator(model)
        logits = torch.zeros(model.config.vocab_size)
        logits[0] = 100
        scores = runner._body_logits(logits, [], GenerationConfig())
        self.assertTrue(torch.isfinite(scores[0]))
        self.assertEqual(int(scores.argmax()), 0)

    def test_streaming_keeps_multibyte_characters(self):
        class ByteTokenizer:
            def decode(self, tokens, skip_special_tokens=True):
                values = {2: b"\xe4", 3: b"\xb8", 4: b"\xad", 5: b"!"}
                return b"".join(values[t] for t in tokens).decode("utf-8", errors="replace")

        parts = []
        streamer = _Streamer(parts.append, ByteTokenizer())
        tokens = [2, 3, 4, 5]
        for token in tokens:
            streamer.push(token)
        streamer.finish()
        self.assertEqual("".join(parts), "\u4e2d!")
        self.assertNotIn("\ufffd", "".join(parts))

    def test_sampling_validation_rejects_nan_and_empty_distributions(self):
        for changes in (dict(top_p=0), dict(top_p=-0.1), dict(top_k=-1),
                        dict(top_k=1.5), dict(max_new_tokens=-1),
                        dict(temperature=float("nan")), dict(repetition_penalty=0)):
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):
                    GenerationConfig(**changes)

    def test_invalid_input_shape_is_reported_as_value_error(self):
        model = build()
        for ids in (torch.tensor(5), torch.empty(1, 0, dtype=torch.long),
                    torch.ones(1, 1, 1, dtype=torch.long)):
            with self.assertRaises(ValueError):
                generate(model, ids)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_seeded_cuda_sampling_uses_device_generators(self):
        model = build().cuda()
        ids = torch.tensor([[5, 7, 9]], device="cuda")
        config = GenerationConfig(max_new_tokens=4, do_sample=True, temperature=1.0,
                                  seed=17, idea_seed=19, stop_threshold=2.0)
        a = generate(model, ids, config)
        b = generate(model, ids, config)
        self.assertTrue(torch.equal(a.sequences, b.sequences))


class RelationValidityTest(unittest.TestCase):
    def test_phrase_lookup_does_not_join_discontinuous_positions(self):
        memory = HierarchicalMemory(small(leaf_tokens=2))
        memory.set_decoder(lambda token: {5: "a", 6: "b", 7: "c"}[token])
        memory.add(5, 0)
        memory.add(6, 10)
        memory.add(7, 11)
        self.assertEqual(memory.find("ab"), [])
        self.assertEqual(memory.find("bc"), [10])

    def test_zero_read_budgets_are_empty_and_negative_budgets_fail(self):
        memory = HierarchicalMemory(small(leaf_tokens=2))
        for token in (5, 6, 7, 8):
            memory.add(token)
        self.assertEqual(memory.recent_tokens(0), [])
        self.assertEqual(memory.candidate_leaves(4, 0), [])
        with self.assertRaises(ValueError):
            memory.recent_tokens(-1)
        with self.assertRaises(ValueError):
            memory.candidate_leaves(4, -1)

    def test_read_accepts_flat_and_multikey_hidden_banks(self):
        config = small()
        retriever = TwoHopRetriever(config)
        keys = torch.randn(4, config.hidden_size)
        query = torch.randn(config.hidden_size)
        for spans in ([0], [0, 2]):
            a = retriever.read(query, keys, spans)
            b = retriever.read(query[None], keys[:, None], spans)
            self.assertEqual(tuple(a.shape), (1, config.hidden_size))
            torch.testing.assert_close(a, b)
        empty = retriever.score_nodes(query, torch.empty(0, 1, config.hidden_size))
        self.assertEqual(tuple(empty.shape), (1, 0))

    def test_second_hop_ignores_future_or_superseded_edges(self):
        config = small(leaf_tokens=2, retrieval_branch=1, retrieval_read_spans=2)
        for start, close in ((20, -1), (0, 5)):
            memory = HierarchicalMemory(config)
            memory.set_decoder(lambda token: {5: "a", 6: "b", 7: "c"}[token])
            for token in (5, 5, 6, 6, 7, 7):
                memory.add(token)
            edge = memory.add_relation("a", "link", "c", start, node_id=0)
            edge.end = close
            retriever = TwoHopRetriever(config)
            query = torch.zeros(1, config.hidden_size)
            keys = torch.zeros(3, 1, config.hidden_size)
            with patch.object(retriever, "score_nodes", return_value=torch.tensor([[3., 2., 1.]])), \
                 patch.object(retriever, "should_trigger", return_value=torch.ones(1)):
                output = retriever.retrieve(memory, query, keys, position=10)
            self.assertEqual(output.hop2_span_ids, [1])


class ReleaseMetadataTest(unittest.TestCase):
    """The four places a version number is written have drifted apart before, so they are pinned here.

    `geolognet.__version__` stayed at 0.1.0 through the whole 0.2.0 release while `pyproject.toml` said
    0.2.0, which is the kind of defect a release page hides: an installed wheel reports a version no
    changelog section or tag corresponds to.
    """

    root = Path(__file__).resolve().parents[1]

    def read(self, name):
        return (self.root / name).read_text(encoding="utf-8")

    def test_declared_versions_agree(self):
        import geolognet
        pyproject = re.search(r'^version = "([^"]+)"', self.read("pyproject.toml"), re.M)
        self.assertIsNotNone(pyproject, "pyproject.toml declares no version")
        citation = set(re.findall(r'^version: "([^"]+)"', self.read("CITATION.cff"), re.M))
        self.assertEqual(len(citation), 1, f"CITATION.cff carries more than one version: {citation}")
        self.assertEqual(geolognet.__version__, pyproject.group(1))
        self.assertEqual(geolognet.__version__, citation.pop())

    def test_changelog_documents_the_version(self):
        import geolognet
        self.assertRegex(self.read("CHANGELOG.md"),
            rf'(?m)^## \[{re.escape(geolognet.__version__)}\] - \d{{4}}-\d{{2}}-\d{{2}}',
            "the declared version has no dated section in CHANGELOG.md")

    def test_shipped_files_do_not_hardcode_a_local_path(self):
        # Scope: everything a stranger runs or reads as instruction -- the package, the tools, the tests,
        # the workflows and the prose under docs/. Raw records under `docs/measurements/` are kept byte-for-byte
        # as the tool wrote them, because editing a published measurement is worse than the path it reveals; as
        # of this release exactly one archived record (docs/measurements/expert-update-20261205.json, 7 fields)
        # still carries the author's machine layout, and it is excluded here so that exclusion stays auditable.
        roots = ("geolognet", "tools", "tests", ".github")
        files = [path for name in ("README.md", "CONTRIBUTING.md", "CHANGELOG.md", "SECURITY.md",
            "CODE_OF_CONDUCT.md", "CITATION.cff", "pyproject.toml") for path in [self.root / name]
            if path.is_file()]
        files += [path for name in roots for path in (self.root / name).rglob("*") if path.is_file()]
        files += list((self.root / "docs").glob("*.md")) if (self.root / "docs").is_dir() else []
        pattern = re.compile(r"[A-Za-z]:\\\\?Users\\\\?|/home/[^/\\\\]+/GeoLogNet")
        offenders = []
        for path in files:
            if "__pycache__" in path.parts or path.suffix in {".pt", ".bin", ".safetensors"}:
                continue
            if pattern.search(path.read_text(encoding="utf-8", errors="ignore")):
                offenders.append(str(path.relative_to(self.root)).replace("\\", "/"))
        self.assertEqual(offenders, [], f"machine-local paths shipped in: {offenders}")


if __name__ == "__main__":
    unittest.main()
