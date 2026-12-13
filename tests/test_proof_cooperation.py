import inspect
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from geolognet import ProofConfig, ProofFact, SparseProofReasoner
from geolognet.proof_cooperation import ProofTrace
from tools.train_proof_cooperation import (comparison_batch, offline_entails, router_batch,
                                           test_sets, transition_batch)


class ProofCooperationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(4)
        self.model = SparseProofReasoner(ProofConfig(gln_width=8,router_width=8)).eval()

    def test_only_integer_addresses_cross_router_to_gln(self):
        fields = inspect.signature(self.model.select_address).parameters
        for forbidden in ('goal','target','relation','query','hidden'):
            self.assertNotIn(forbidden,fields)
        self.assertNotIn('transformer', inspect.getsource(type(self.model.gln)))
        self.assertFalse(any(isinstance(m,torch.nn.MultiheadAttention) for m in self.model.gln.modules()))
        self.assertEqual(self.model.router.address_action.out_features,3)
        self.assertFalse(hasattr(self.model.router,'object_head'))
        self.assertFalse(hasattr(self.model.router,'compare_head'))

    def test_changing_router_weights_cannot_change_gln_given_same_addresses(self):
        facts = [ProofFact(0,1),ProofFact(1,2),ProofFact(5,6)]
        query = ProofFact(0,2)
        first = self.model.reason(facts,query,forced_addresses=[0,1,2])
        with torch.no_grad():
            for p in self.model.router.parameters():
                p.normal_(mean=100.,std=10.)
        second = self.model.reason(facts,query,forced_addresses=[0,1,2])
        self.assertEqual(first,second)

    def test_router_cannot_observe_direction_or_relation_type(self):
        a = [ProofFact(0,1,0),ProofFact(1,2,0),ProofFact(3,4,0)]
        b = [ProofFact(1,0,1),ProofFact(2,1,1),ProofFact(4,3,1)]
        trace_a,trace_b = ProofTrace(),ProofTrace()
        tree_a,tree_b = self.model._build(a,trace_a),self.model._build(b,trace_b)
        seen=[]
        hook=self.model.router.register_forward_pre_hook(lambda module,inputs:seen.append(inputs[0].detach().clone()))
        self.model.select_address(tree_a,0,trace_a)
        length=len(seen)
        self.model.select_address(tree_b,0,trace_b)
        hook.remove()
        self.assertGreater(length,0)
        for x,y in zip(seen[:length],seen[length:]):
            torch.testing.assert_close(x,y,atol=0,rtol=0)
        self.assertTrue(all(tuple(x.shape)==(1,26,3) for x in seen))

    def test_renaming_equivariance_of_gln_and_router(self):
        x,metadata,_,_,_=transition_batch(random.Random(4),16)
        compare,_=comparison_batch(random.Random(5),16)
        address,_=router_batch(random.Random(6),16)
        permutation=torch.randperm(26)
        with torch.no_grad():
            before=self.model.gln(x,metadata)
            after=self.model.gln(x[:,permutation],metadata)
            torch.testing.assert_close(before.subject_logits[:,permutation],after.subject_logits)
            torch.testing.assert_close(before.object_logits[:,permutation],after.object_logits)
            torch.testing.assert_close(before.applicable_logits,after.applicable_logits)
            torch.testing.assert_close(self.model.gln.compare(compare),self.model.gln.compare(compare[:,permutation]))
            torch.testing.assert_close(self.model.router(address),self.model.router(address[:,permutation]),atol=2e-6,rtol=2e-6)

    def test_local_transition_labels_are_semantically_correct(self):
        for seed in range(10):
            x,meta,subject,obj,valid=transition_batch(random.Random(seed),128)
            for i in range(len(x)):
                anchor,frontier,left,right=x[i].argmax(0).tolist()
                task=int(meta[i,1])
                available=bool(meta[i,4])
                read_type=int(meta[i,3])
                applicable=available and task==read_type and (frontier==left or (task==0 and frontier==right))
                self.assertEqual(bool(valid[i]),applicable)
                if applicable:
                    expected=right if frontier==left else left
                    self.assertEqual(int(subject[i]),anchor)
                    self.assertEqual(int(obj[i]),expected)
            compare,labels=comparison_batch(random.Random(seed),128)
            for features,label in zip(compare,labels):
                l,r,ql,qr=features.argmax(0).tolist()
                self.assertEqual(bool(label),l==ql and r==qr)

    def test_fixed_size_router_budget_and_persistent_tree_updates(self):
        facts=[ProofFact(i,i+1) for i in range(20)]
        model=SparseProofReasoner(ProofConfig(max_route_actions=1,max_reads=3)).eval()
        trace=ProofTrace()
        tree=model._build(facts,trace)
        descriptor=tree.descriptor.clone()
        changed=model._remove(tree,3,trace)
        torch.testing.assert_close(tree.descriptor,descriptor)
        self.assertEqual(float(changed.descriptor.sum()),38.)
        with patch.object(model.gln,'compare',return_value=torch.tensor([[10.,-10.]])):
            result=model.reason(facts,ProofFact(0,20))
        self.assertLessEqual(result.trace.route_actions,1)
        self.assertLessEqual(result.trace.descriptor_reads,2)
        self.assertLessEqual(result.trace.fact_reads,3)
        self.assertEqual(result.status,'budget_exhausted')
        self.assertEqual(result.trace.index_nodes_built,39)

    def test_derived_nodes_have_causal_sources_and_old_facts_immutable(self):
        from geolognet.proof_cooperation import KernelOutput
        facts=[ProofFact(0,1),ProofFact(1,2)]
        def transition(coords,metadata):
            read_right=coords[:,:,3].argmax(-1)
            lhs=torch.full((1,26),-10.)
            rhs=lhs.clone()
            lhs[0,0]=10
            rhs[0,read_right[0]]=10
            return KernelOutput(lhs,rhs,torch.tensor([[-10.,10.]]))
        with patch.object(self.model.gln,'forward',side_effect=transition), patch.object(self.model.gln,'compare',return_value=torch.tensor([[10.,-10.]])):
            result=self.model.reason(facts,ProofFact(0,2),forced_addresses=[0,1])
        self.assertEqual(facts,[ProofFact(0,1),ProofFact(1,2)])
        self.assertEqual(result.trace.derived[0]['sources'],[0])
        self.assertEqual(result.trace.derived[1]['sources'],[2,1])
        self.assertEqual(result.trace.derived[1]['object'],2)

    def test_no_solver_or_labels_in_autonomous_model_inference(self):
        facts=[ProofFact(0,1),ProofFact(1,2)]
        with patch('tools.train_proof_cooperation.offline_entails',side_effect=AssertionError('solver used')):
            result=self.model.reason(facts,ProofFact(0,2))
        self.assertIn(result.status,('proved','not_proved','budget_exhausted'))
        with self.assertRaises(ValueError):
            self.model.reason(facts,ProofFact(0,2),forced_addresses=[999])
        with self.assertRaises(ValueError):
            self.model.reason(facts,ProofFact(0,99))
        self.assertEqual(self.model.reason([],ProofFact(0,2)).status,'not_proved')

    def test_query_target_cannot_change_transition_or_routing_features(self):
        # Compare stops are allowed to depend on target; a given neural inference
        # step and its retrieval address are target-blind by construction.
        x,m=self.model.transition_inputs(ProofFact(0,1),ProofFact(1,2),0)
        same_x,same_m=self.model.transition_inputs(ProofFact(0,1),ProofFact(1,2),0)
        torch.testing.assert_close(x,same_x)
        torch.testing.assert_close(m,same_m)
        with patch.object(self.model.gln,'compare',return_value=torch.tensor([[10.,-10.]])):
            a=self.model.reason([ProofFact(0,1),ProofFact(1,2)],ProofFact(0,2),forced_addresses=[0,1])
            b=self.model.reason([ProofFact(0,1),ProofFact(1,2)],ProofFact(0,5),forced_addresses=[0,1])
        self.assertEqual(a.trace.derived,b.trace.derived)
        self.assertEqual(a.trace.attempts,b.trace.attempts)

    def test_separate_gradients_and_roundtrip(self):
        self.model.train()
        x,meta,_,_,valid=transition_batch(random.Random(1),16)
        result=self.model.gln(x,meta)
        F=torch.nn.functional
        F.cross_entropy(result.applicable_logits,valid).backward()
        self.assertTrue(any(p.grad is not None for p in self.model.gln.parameters()))
        self.assertTrue(all(p.grad is None for p in self.model.router.parameters()))
        self.model.zero_grad(set_to_none=True)
        address,legal=router_batch(random.Random(3),16)
        logits=self.model.router(address)
        loss=-torch.logsumexp(F.log_softmax(logits,-1).masked_fill(~legal,-torch.inf),-1).mean()
        loss.backward()
        self.assertTrue(all(p.grad is None for p in self.model.gln.parameters()))
        self.assertTrue(any(p.grad is not None for p in self.model.router.parameters()))
        self.model.eval()
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            self.model.save_pretrained(directory)
            loaded=SparseProofReasoner.from_pretrained(directory)
            before=self.model.reason([ProofFact(0,1)],ProofFact(0,1))
            after=loaded.reason([ProofFact(0,1)],ProofFact(0,1))
            self.assertEqual(before,after)

    def test_balanced_graph_test_labels_and_unseen_variables(self):
        for name,rows in test_sets(8).items():
            self.assertEqual(sum(e['positive'] for e in rows),4)
            for e in rows:
                self.assertEqual(e['positive'],offline_entails(e))
                if name.endswith('unseen_symbols'):
                    values={v for f in e['facts'] for v in (f['subject'],f['object'])}
                    self.assertTrue(values<=set(range(18,26)))

    def test_reflexive_verdict_is_issued_by_gln_not_a_python_shortcut(self):
        with patch.object(self.model.gln,'compare',return_value=torch.tensor([[-10.,10.]])):
            accepted=self.model.reason([],ProofFact(0,0))
        with patch.object(self.model.gln,'compare',return_value=torch.tensor([[10.,-10.]])):
            rejected=self.model.reason([],ProofFact(0,0))
        self.assertEqual(accepted.status,'proved')
        self.assertEqual(rejected.status,'not_proved')
        self.assertEqual(accepted.trace.route_actions,0)
        self.assertEqual(accepted.trace.comparison_calls,1)


if __name__=='__main__':
    unittest.main()
