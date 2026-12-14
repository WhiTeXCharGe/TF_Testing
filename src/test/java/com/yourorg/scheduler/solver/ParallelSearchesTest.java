package com.yourorg.scheduler.solver;

import static org.junit.jupiter.api.Assertions.assertEquals;

import org.junit.jupiter.api.Test;

class ParallelSearchesTest {

    private static int searches(Long seed, Integer parallel) {
        return TwoStageRunner.parallelSearches(new TimerConfig(1, 1, true, false, 1, 1, seed, parallel));
    }

    private static final int BY_DEFAULT = Math.min(4, Runtime.getRuntime().availableProcessors());

    @Test
    void four_searches_without_a_setting() {
        assertEquals(BY_DEFAULT, searches(null, null));
    }

    @Test
    void one_means_a_single_search() {
        assertEquals(1, searches(null, 1));
    }

    @Test
    void a_random_seed_means_a_single_search_unless_the_number_is_set() {
        assertEquals(1, searches(7L, null));
        assertEquals(3, searches(7L, 3));
    }
}
