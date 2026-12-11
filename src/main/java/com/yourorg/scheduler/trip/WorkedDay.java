package com.yourorg.scheduler.trip;

import java.time.LocalDate;

/**
 * One worked day of one worker that has a region (non-null, non-blank). Region-less days are never passed in.
 *
 * @param flexible true for a day of a Flexible module task; false for a day of a Fixed module row or of a misc task.
 *                 A run of worked days only gets a derived trip when it holds at least one flexible day.
 */
public record WorkedDay(String worker, LocalDate date, String region, boolean flexible) {

    /** A flexible day (the form that every day had before the flag existed). */
    public WorkedDay(String worker, LocalDate date, String region) {
        this(worker, date, region, true);
    }
}
