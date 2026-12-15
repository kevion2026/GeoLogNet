import inspect
import random
import tempfile
import unittest
from unittest.mock import patch

import torch

from geolognet import (IterativeProofConfig, IterativeProofReasoner, ProofFact,
                       SparseProofReasoner)
from geolognet.iterative_propagation import CONTINUE, PROVED, BACKTRACK, UNPROVED
from geolognet.proof_cooperation import KernelOutput
from tools.train_iterative_propagation import control_batch


class IterativePropagationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(12)
        self.model=IterativeProofReasoner(IterativeProofConfig(gln_width=8,max_rounds=128,max_reads=64)).eval()

    @staticmethod
    def control_for_execution_test(comparison,metadata):
        # An explicit teacher is used ONLY to verify operation execution. End-to-end
        # tests/report use the trained neural head, never this test fixture.
        matched=int(comparison.argmax(-1)[0])
        failed,stacked=metadata[0,:2].tolist()
        action=PROVED if matched else BACKTRACK if failed and stacked else UNPROVED if failed else CONTINUE
        logits=torch.full((1,4),-10.)
        logits[0,action]=10
        return logits

    @staticmethod
    def transition_for_execution_test(coordinates,metadata):
        anchor,frontier,left,right=coordinates[0].argmax(0).tolist()
        valid=frontier==left  # directed relation fixture
        subject=torch.full((1,26),-10.)
        obj=subject.clone()
        subject[0,anchor]=10
        obj[0,right]=10
        return KernelOutput(subject,obj,torch.tensor([[-10.,10.]]) if valid else torch.tensor([[10.,-10.]]))

    @staticmethod
    def compare_for_execution_test(x):
        a,b,c,d=x[0].argmax(0).tolist()
        return torch.tensor([[-10.,10.]]) if (a,b)==(c,d) else torch.tensor([[10.,-10.]])

    def patches(self):
        import contextlib
        manager=contextlib.ExitStack()
        manager.enter_context(patch.object(self.model.gln,'forward',side_effect=self.transition_for_execution_test))
        manager.enter_context(patch.object(self.model.gln,'compare',side_effect=self.compare_for_execution_test))
        manager.enter_context(patch.object(self.model.gln.propagation_control,'forward',side_effect=self.control_for_execution_test))
        return manager

    def test_shared_parameters_repeated_until_gln_chooses_halt(self):
        facts=[ProofFact(i,i+1,1) for i in range(6)]
        with self.patches():
            result=self.model.reason(facts,ProofFact(0,6,1),forced_addresses=list(range(6)))
        self.assertEqual(result.status,'proved')
        self.assertEqual(result.trace.kernel_calls,6)
        self.assertEqual(result.trace.rounds,7)
        self.assertEqual([x['object'] for x in result.trace.derived],list(range(1,7)))
        self.assertEqual(result.trace.controls[-1]['action'],'proved')
        self.assertEqual(len([m for m in self.model.modules() if type(m)==type(self.model.gln)]),1)

    def test_dead_end_restores_workspace_and_tries_another_branch(self):
        facts=[ProofFact(0,3,1),ProofFact(0,1,1),ProofFact(1,2,1)]
        with self.patches():
            result=self.model.reason(facts,ProofFact(0,2,1),forced_addresses=[0,None,1,2])
        self.assertEqual(result.status,'proved')
        self.assertEqual(result.trace.backtracks,1)
        self.assertEqual(result.trace.derived[0]['object'],3)
        self.assertEqual(result.trace.derived[1]['object'],1)
        self.assertEqual(result.trace.derived[1]['sources'],[1])
        self.assertEqual(result.trace.derived[2]['sources'],[4,2])
        self.assertEqual(result.trace.final_node,5)

    def test_gl_n_controls_all_terminal_actions_even_when_target_matches(self):
        facts=[ProofFact(0,1,1)]
        with patch.object(self.model.gln.propagation_control,'forward',return_value=torch.tensor([[10.,-10.,-10.,-10.]])):
            result=self.model.reason(facts,ProofFact(0,0,1),forced_addresses=[])
        self.assertEqual(result.status,'budget_exhausted')
        self.assertTrue(result.trace.round_budget_exhausted)
        with patch.object(self.model.gln.propagation_control,'forward',return_value=torch.tensor([[-10.,10.,-10.,-10.]])):
            result=self.model.reason([],ProofFact(0,20,1))
        self.assertEqual(result.status,'proved')  # a mistaken learned verdict is observable, not repaired by Python

    def test_budget_is_unknown_and_does_not_force_a_logical_answer(self):
        self.model.config.max_reads=2
        with self.patches():
            result=self.model.reason([ProofFact(i,i+1,1) for i in range(4)],ProofFact(0,4,1),forced_addresses=list(range(4)))
        self.assertEqual(result.status,'budget_exhausted')
        self.assertEqual(result.trace.kernel_calls,2)
        self.assertTrue(result.trace.read_budget_exhausted)

    def test_completion_at_read_limit_does_not_require_an_extra_fact(self):
        self.model.config.max_reads=2
        with self.patches():
            result=self.model.reason([ProofFact(0,1,1),ProofFact(1,2,1)],ProofFact(0,2,1),forced_addresses=[0,1])
        self.assertEqual(result.status,'proved')
        self.assertEqual(result.trace.fact_reads,2)
        self.assertFalse(result.trace.read_budget_exhausted)

    def test_duplicate_workspace_is_metadata_gln_still_chooses_backtrack(self):
        facts=[ProofFact(0,1,1),ProofFact(1,0,1),ProofFact(0,2,1)]
        with self.patches():
            result=self.model.reason(facts,ProofFact(0,2,1),forced_addresses=[0,1,None,2])
        self.assertEqual(result.status,'proved')
        self.assertEqual(result.trace.duplicate_states,1)
        duplicate_controls=[x for x in result.trace.controls if x['repeated_state']]
        self.assertEqual(duplicate_controls[0]['action'],'backtrack')
        self.assertFalse(duplicate_controls[0]['lookup_failed'])

    def test_invalid_learned_backtrack_ends_as_not_proved_and_is_counted(self):
        with patch.object(self.model.gln.propagation_control,'forward',return_value=torch.tensor([[-10.,-10.,10.,-10.]])):
            result=self.model.reason([],ProofFact(0,1,1))
        self.assertEqual(result.status,'not_proved')
        self.assertEqual(result.trace.backtracks,0)
        self.assertEqual(result.trace.refused_backtracks,1)

    def test_halt_does_not_depend_on_router_latents(self):
        self.assertNotIn('target',inspect.signature(self.model.select_address).parameters)
        facts=[ProofFact(0,1,1),ProofFact(1,2,1)]
        with self.patches():
            a=self.model.reason(facts,ProofFact(0,2,1),forced_addresses=[0,1])
            with torch.no_grad():
                for p in self.model.router.parameters():
                    p.normal_(100,10)
            b=self.model.reason(facts,ProofFact(0,2,1),forced_addresses=[0,1])
        self.assertEqual(a,b)
        self.assertFalse(any(isinstance(m,torch.nn.MultiheadAttention) for m in self.model.gln.modules()))

    def test_control_training_labels_cover_all_operations_consistently(self):
        x,metadata,labels=control_batch(random.Random(4),256,32,128)
        counts=torch.bincount(labels,minlength=4)
        self.assertEqual(counts.tolist(),[64]*4)
        for features,meta,label in zip(x,metadata,labels):
            a,b,c,d=features.argmax(0).tolist()
            matched=(a,b)==(c,d)
            expected=PROVED if matched else BACKTRACK if meta[0] and meta[1] else UNPROVED if meta[0] else CONTINUE
            self.assertEqual(int(label),expected)

    def test_explicit_migration_save_load_and_old_model_are_separate(self):
        base=SparseProofReasoner().eval()
        migrated=IterativeProofReasoner.from_step_model(base)
        for name,p in base.gln.named_parameters():
            torch.testing.assert_close(p,dict(migrated.gln.named_parameters())[name])
        for name,p in base.router.named_parameters():
            torch.testing.assert_close(p,dict(migrated.router.named_parameters())[name])
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            migrated.save_pretrained(directory)
            loaded=IterativeProofReasoner.from_pretrained(directory)
            for name,p in migrated.named_parameters():
                torch.testing.assert_close(p,dict(loaded.named_parameters())[name])
        with self.assertRaises(ValueError):
            IterativeProofConfig(max_rounds=0)
        self.assertFalse(hasattr(base.gln,'propagation_control'))


if __name__=='__main__':
    unittest.main()
