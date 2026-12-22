import type { Trip } from '../types/schedule';

// Trips (stored FI/FO pairs, see GanttChartEditor_TripFifo_Design20261023.md
// §2) have no natural id in the YAML, but undo/redo and cross-participant sync
// need one that is IDENTICAL on every client that loads the same data. Like
// assignment ids (reducer.ts withAssignmentIds), it is derived from the trip's
// own identifying fields, so no network coordination is needed. A clash
// (same worker+region+start date twice) gets a `~2`, `~3`, … suffix, which is
// deterministic given list order. Never written to YAML.
// The single validity rule for a stored trip: reducer UPSERT_TRIP, undo
// capture and the dispatch wrapper all use it, so they ignore exactly the
// same payloads.
// Dates must be strict YYYY-MM-DD: <input type="date"> can yield a 5/6-digit
// year (e.g. `20255-09-30`), which compares as a larger string but is rejected
// by the constraint server and does not survive a YAML round trip.
const ISO_DATE = /^\d{4}-\d{2}-\d{2}$/;
export function isIsoDateString(d: unknown): d is string {
  return typeof d === 'string' && ISO_DATE.test(d);
}

export function isValidTrip(t: Trip | null | undefined): boolean {
  if (!t || typeof t !== 'object') return false;
  return (
    !!t._id && !!t.worker && !!t.region &&
    isIsoDateString(t.startDate) && isIsoDateString(t.endDate) &&
    t.startDate <= t.endDate // FI = FO is a one-day trip
  );
}

export function tripIdFor(
  existingIds: Iterable<string>,
  worker: string,
  region: string,
  startDate: string,
): string {
  const used = existingIds instanceof Set ? (existingIds as Set<string>) : new Set(existingIds);
  const base = `trip:${worker}:${region}:${startDate}`;
  if (!used.has(base)) return base;
  let n = 2;
  while (used.has(`${base}~${n}`)) n++;
  return `${base}~${n}`;
}

// Fill `_id` on every trip, in list order, against the ids assigned so far.
// An existing `_id` is kept only if no earlier trip already uses it;
// otherwise (or when empty) it is reassigned with tripIdFor.
export function withTripIds(trips: Trip[]): Trip[] {
  const used = new Set<string>();
  return trips.map(t => {
    const id = t._id && !used.has(t._id)
      ? t._id
      : tripIdFor(used, t.worker, t.region, t.startDate);
    used.add(id);
    return id === t._id ? t : { ...t, _id: id };
  });
}
