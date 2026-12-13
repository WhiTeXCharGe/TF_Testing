package com.yourorg.scheduler.solver.moves;

import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.SequencedCollection;

import ai.timefold.solver.core.preview.api.domain.metamodel.PlanningVariableMetaModel;
import ai.timefold.solver.core.preview.api.move.Move;
import ai.timefold.solver.core.preview.api.move.MutableSolutionView;

import com.yourorg.scheduler.model.SinglePassPlan;

/** Several variable changes applied as one step, so the score is only looked at after all of them. */
final class CompoundMove implements Move<SinglePassPlan> {

    record Change(Object entity, String variable, Object value) {}

    private final String kind;
    private final List<Change> changes;

    CompoundMove(String kind, List<Change> changes) {
        this.kind = kind;
        this.changes = changes;
    }

    List<Change> changes() { return changes; }

    @Override
    @SuppressWarnings("unchecked")
    public void execute(MutableSolutionView<SinglePassPlan> view) {
        for (Change c : changes) {
            var variable = (PlanningVariableMetaModel<SinglePassPlan, Object, Object>) (Object) view
                    .getSolutionMetaModel()
                    .entity((Class<Object>) c.entity().getClass())
                    .variable(c.variable());
            view.changeVariable(variable, c.entity(), c.value());
        }
    }

    @Override
    public SequencedCollection<Object> getPlanningEntities() {
        LinkedHashSet<Object> out = new LinkedHashSet<>();
        for (Change c : changes) out.add(c.entity());
        return out;
    }

    @Override
    public SequencedCollection<Object> getPlanningValues() {
        List<Object> out = new ArrayList<>(changes.size());
        for (Change c : changes) out.add(c.value());
        return out;
    }

    @Override
    public String describe() { return kind; }

    @Override
    public String toString() { return kind + changes; }
}
