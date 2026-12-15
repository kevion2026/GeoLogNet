"""Domain-free foundation tests plus actual GLN stepped execution equivalence."""
from dataclasses import dataclass, field
import unittest

import torch

from geolognet import (ControlDecision, IterativeProofConfig, IterativeProofReasoner,
    ProofFact, PropagationAction, PropagationBudget, PropagationProposal, PropagationTrace,
    RecurrentPropagationFramework)


@dataclass
class ToyTrace(PropagationTrace):
    nodes: list = field(default_factory=list)


class ToyAdapter:
    """A deterministic fixture, not a neural model or published reasoning result."""
    def control(self, session):
        if len(session.workspace.state) >= 2:
            return ControlDecision(PropagationAction.FINISH,1.)
        return ControlDecision(PropagationAction.CONTINUE,1.)

    def retrieve(self, session):
        if not session.charge_route():
            return None
        return next(iter(session.workspace.remaining_index),None)

    def validate_address(self, session, address):
        if address not in session.workspace.remaining_index:
            raise ValueError('invisible address')

    def infer(self, session, address):
        return PropagationProposal(True,session.workspace.state+(address,))

    def remove(self, session, index, address):
        return tuple(x for x in index if x!=address)

    def commit(self, session, address, state):
        node_id=len(session.trace.nodes)
        session.trace.nodes.append(dict(id=node_id,source=address,
                                       predecessor=session.workspace.predecessor,state=state))
        return node_id

    def state_key(self, state):
        return state


class FoundationTests(unittest.TestCase):
    def setUp(self):
        self.framework=RecurrentPropagationFramework()
        self.adapter=ToyAdapter()

    def session(self,**kwargs):
        return self.framework.start(self.adapter,(),(0,1,2),trace=ToyTrace(),**kwargs)

    def test_domain_free_step_and_full_execution_match(self):
        a,b=self.session(),self.session()
        self.framework.run(self.adapter,a)
        self.framework.step(self.adapter,b)
        self.assertEqual(b.status,'running')
        while not b.done:
            self.framework.advance(self.adapter,b,rounds=1)
        self.assertEqual(a,b)
        self.assertEqual(a.status,'completed')
        self.assertEqual(a.workspace.state,(0,1))
        self.assertEqual(a.trace.reads,2)
        self.assertEqual(a.trace.rounds,3)

    def test_snapshot_is_independent_and_budget_does_not_restart(self):
        original=self.session(budget=PropagationBudget(max_rounds=2))
        self.framework.advance(self.adapter,original,rounds=1)
        clone=original.fork()
        self.framework.advance(self.adapter,clone)
        self.assertEqual(clone.status,'budget_exhausted')
        self.assertTrue(clone.trace.round_budget_exhausted)
        self.assertEqual(original.trace.rounds,1)
        self.assertEqual(len(original.trace.nodes),1)
        self.assertEqual(len(original.stack),1)
        self.assertEqual(len(clone.stack),2)
        self.framework.advance(self.adapter,clone,rounds=1)
        self.assertEqual(clone.trace.rounds,2)

    def test_route_charge_reserves_work_without_overrun(self):
        session=self.session(budget=PropagationBudget(max_route_actions=1))
        self.framework.advance(self.adapter,session)
        self.assertEqual(session.status,'budget_exhausted')
        self.assertEqual(session.trace.route_actions,1)
        self.assertEqual(session.trace.reads,1)
        with self.assertRaises(ValueError):
            session.charge_route(0)

    def test_routing_cannot_pass_hidden_payloads(self):
        class BadRouter(ToyAdapter):
            def retrieve(self,session):
                return (0,[1.,2.,3.])
        with self.assertRaisesRegex(TypeError,'integer address'):
            self.framework.advance(BadRouter(),self.session())

    def test_bad_control_is_not_replaced_by_a_handwritten_policy(self):
        class BadControl(ToyAdapter):
            def control(self,session):
                return ControlDecision(PropagationAction.BACKTRACK,1.)
        session=self.session()
        self.framework.advance(BadControl(),session)
        self.assertEqual(session.status,'stopped')
        self.assertEqual(session.trace.reads,0)
        self.assertEqual(session.trace.refused_backtracks,1)
        self.assertEqual(session.trace.backtracks,0)
        with self.assertRaises(ValueError):
            ControlDecision(99,1.)
        with self.assertRaises(ValueError):
            ControlDecision(PropagationAction.CONTINUE,float('nan'))
        with self.assertRaises(TypeError):
            PropagationProposal([True],(1,))
        with self.assertRaises(TypeError):
            self.session(budget={})
        with self.assertRaises(TypeError):
            self.framework.advance(self.adapter,{})

    def test_custom_stop_and_backtrack_work_for_nonlogic_states(self):
        class Scripted(ToyAdapter):
            def control(self,session):
                schedule=[PropagationAction.CONTINUE,PropagationAction.CONTINUE,
                          PropagationAction.BACKTRACK,PropagationAction.CONTINUE,PropagationAction.STOP]
                return ControlDecision(schedule[session.trace.rounds],1.)
        session=self.session(diagnostic_addresses=[0,None,1])
        self.framework.advance(Scripted(),session)
        self.assertEqual(session.status,'stopped')
        self.assertEqual(session.workspace.state,(1,))
        self.assertEqual(session.trace.backtracks,1)
        self.assertEqual(session.trace.nodes[-1]['predecessor'],None)


class GLNFoundationIntegrationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(9)
        self.model=IterativeProofReasoner(IterativeProofConfig(gln_width=8,max_rounds=16)).eval()
        self.facts=[ProofFact(0,1,1),ProofFact(1,2,1)]
        self.query=ProofFact(0,2,1)

    def test_neural_full_step_and_fork_share_the_one_executor(self):
        full=self.model.reason(self.facts,self.query)
        session=self.model.start_reasoning(self.facts,self.query)
        self.model.advance_reasoning(session,rounds=1)
        fork=session.fork()
        result=self.model.run_reasoning(session)
        fork_result=self.model.run_reasoning(fork)
        self.assertEqual(full,result)
        self.assertEqual(result,fork_result)
        self.assertEqual(result.trace.reads,result.trace.fact_reads)

    def test_reading_a_partial_result_is_explicitly_rejected(self):
        session=self.model.start_reasoning(self.facts,self.query)
        with self.assertRaisesRegex(ValueError,'still running'):
            self.model.reasoning_result(session)
        self.assertEqual(session.trace.rounds,0)

    def test_weight_configuration_and_owner_changes_invalidate_sessions(self):
        session=self.model.start_reasoning(self.facts,self.query)
        with torch.no_grad():
            self.model.gln.subject_head.weight.add_(.1)
        with self.assertRaisesRegex(ValueError,'stale'):
            self.model.advance_reasoning(session)
        session=self.model.start_reasoning(self.facts,self.query)
        self.model.config.max_rounds+=1
        with self.assertRaisesRegex(ValueError,'stale'):
            self.model.advance_reasoning(session)
        other=IterativeProofReasoner(self.model.config).eval()
        with self.assertRaisesRegex(ValueError,'different model'):
            other.advance_reasoning(self.model.start_reasoning(self.facts,self.query))

    def test_random_diagnostic_rng_belongs_to_the_session_snapshot(self):
        from unittest.mock import patch
        seed=torch.Generator().manual_seed(7)
        session=self.model.start_reasoning(self.facts,self.query,random_routes=True,generator=seed)
        first,second=session.fork(),session.fork()
        initial=session.context.generator_state.clone()
        with patch.object(self.model.gln.propagation_control,'forward',
                          return_value=torch.tensor([[10.,-10.,-10.,-10.]])):
            a=self.model.run_reasoning(first)
            b=self.model.run_reasoning(second)
        self.assertEqual(a,b)
        self.assertGreater(a.trace.route_actions,0)
        self.assertFalse(torch.equal(initial,first.context.generator_state))
        self.assertTrue(torch.equal(initial,session.context.generator_state))

    def test_excluded_diagnostic_addresses_are_not_reopened(self):
        # A domain adapter must validate both visibility and current-workspace membership.
        from geolognet.iterative_propagation import ProofPropagationAdapter
        session=self.model.start_reasoning(self.facts,self.query)
        adapter=ProofPropagationAdapter(self.model)
        index=adapter.remove(session,session.workspace.remaining_index,0)
        from dataclasses import replace
        session.workspace=replace(session.workspace,remaining_index=index)
        with self.assertRaisesRegex(ValueError,'excluded'):
            adapter.validate_address(session,0)
        with self.assertRaises(ValueError):
            adapter.validate_address(session,9)


if __name__=='__main__':
    unittest.main()
