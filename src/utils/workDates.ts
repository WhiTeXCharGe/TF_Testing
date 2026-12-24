import type { Assignment, WorkDate } from '../types/schedule';
import { generateDateRange, isWeekend } from './dateUtils';

/** The days with work on them (every listed day when none has hours), in order. */
export function workedDates(assignment: Pick<Assignment, 'workDateList'>): string[] {
  const withHours = assignment.workDateList.filter(w => w.hour > 0);
  return (withHours.length > 0 ? withHours : assignment.workDateList).map(w => w.date).sort();
}

/**
 * The work dates of a task whose range changes to [newStart, newEnd]: days outside the new range are dropped and
 * weekdays outside the old range are added. A gap inside the old range stays a gap.
 */
export function workDatesForRange(
  assignment: Pick<Assignment, 'startDate' | 'endDate' | 'workDateList'>,
  newStart: string,
  newEnd: string,
): WorkDate[] {
  const hour = assignment.workDateList.find(w => w.hour > 0)?.hour ?? 8;
  const kept = assignment.workDateList.filter(w => w.date >= newStart && w.date <= newEnd);
  const listed = new Set(kept.map(w => w.date));
  const nothingListed = assignment.workDateList.length === 0;
  const added = generateDateRange(newStart, newEnd)
    .filter(d => !listed.has(d) && !isWeekend(d)
      && (nothingListed || d < assignment.startDate || d > assignment.endDate))
    .map(date => ({ date, hour }));
  const list = [...kept, ...added].sort((a, b) => a.date.localeCompare(b.date));
  return list.length > 0 ? list : [{ date: newStart, hour }];
}
