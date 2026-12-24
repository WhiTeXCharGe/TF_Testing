import { workDatesForRange } from '../../utils/workDates';

const days = (list: { date: string }[]) => list.map(w => w.date.slice(8)).join(',');
// Worked Mon 05, Tue 06, Fri 09, Mon 12 January 2026 (07 and 08 are a gap).
const gapped = {
  startDate: '2026-01-05',
  endDate: '2026-01-12',
  workDateList: ['05', '06', '09', '12'].map(d => ({ date: `2026-01-${d}`, hour: 6 })),
};

describe('workDatesForRange', () => {
  it('extending the end adds only weekdays after the last worked day, never the gap', () => {
    const list = workDatesForRange(gapped, '2026-01-05', '2026-01-14');
    expect(days(list)).toBe('05,06,09,12,13,14');
    expect(list[list.length - 1].hour).toBe(6);
  });

  it('extending the start adds only weekdays before the first worked day', () => {
    expect(days(workDatesForRange(gapped, '2026-01-02', '2026-01-12'))).toBe('02,05,06,09,12');
  });

  it('shortening drops the days outside and keeps the gap', () => {
    expect(days(workDatesForRange(gapped, '2026-01-05', '2026-01-10'))).toBe('05,06,09');
  });

  it('an edge that did not move adds nothing on its side', () => {
    const trailing = { ...gapped, endDate: '2026-01-15' };
    expect(days(workDatesForRange(trailing, '2026-01-02', '2026-01-15'))).toBe('02,05,06,09,12');
  });

  it('with no work dates at all, every weekday of the range is added', () => {
    const none = { startDate: '2026-01-05', endDate: '2026-01-06', workDateList: [] };
    expect(days(workDatesForRange(none, '2026-01-05', '2026-01-12'))).toBe('05,06,07,08,09,12');
  });

  it('never returns an empty list', () => {
    expect(days(workDatesForRange(gapped, '2026-01-07', '2026-01-08'))).toBe('07');
  });
});
