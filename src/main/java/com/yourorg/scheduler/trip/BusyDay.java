package com.yourorg.scheduler.trip;

import java.time.LocalDate;

/**
 * A day on which a worker works on any task at all (module, misc or Fixed row, with or without a region). A derived
 * trip must not put its FI or FO on such a day ({@link TripDeriver}).
 *
 * @param task id of the operation / misc task, for the message only (may be null)
 */
public record BusyDay(String worker, LocalDate date, String task) {
}
