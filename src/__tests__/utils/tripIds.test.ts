import { isValidTrip, tripIdFor, withTripIds } from '../../utils/tripIds';
import type { Trip } from '../../types/schedule';

const trip = (over: Partial<Trip> = {}): Trip => ({
  _id: '',
  worker: 'w1',
  startDate: '2025-09-07',
  endDate: '2025-09-13',
  region: 'r2',
  planFlexibility: 'Flexible',
  ...over,
});

describe('tripIdFor', () => {
  it('returns trip:<worker>:<region>:<startDate> when unused', () => {
    expect(tripIdFor([], 'w1', 'r2', '2025-09-07')).toBe('trip:w1:r2:2025-09-07');
  });

  it('appends ~2, ~3 … on a clash', () => {
    const base = 'trip:w1:r2:2025-09-07';
    expect(tripIdFor([base], 'w1', 'r2', '2025-09-07')).toBe(`${base}~2`);
    expect(tripIdFor([base, `${base}~2`], 'w1', 'r2', '2025-09-07')).toBe(`${base}~3`);
  });

  it('accepts any iterable (Set or array)', () => {
    expect(tripIdFor(new Set(['trip:w1:r2:2025-09-07']), 'w1', 'r2', '2025-09-07')).toBe('trip:w1:r2:2025-09-07~2');
  });
});

describe('withTripIds', () => {
  it('assigns plain ids to distinct trips', () => {
    const out = withTripIds([trip(), trip({ startDate: '2025-09-21', endDate: '2025-09-25' }), trip({ worker: 'w2' })]);
    expect(out.map(t => t._id)).toEqual([
      'trip:w1:r2:2025-09-07',
      'trip:w1:r2:2025-09-21',
      'trip:w2:r2:2025-09-07',
    ]);
  });

  it('suffixes clashes in list order', () => {
    const out = withTripIds([trip(), trip({ endDate: '2025-09-20' }), trip({ endDate: '2025-09-25' })]);
    expect(out.map(t => t._id)).toEqual([
      'trip:w1:r2:2025-09-07',
      'trip:w1:r2:2025-09-07~2',
      'trip:w1:r2:2025-09-07~3',
    ]);
  });

  it('equal input gives equal output (deterministic across clients)', () => {
    const make = () => [trip(), trip({ endDate: '2025-09-20' }), trip({ worker: 'w2' })];
    expect(withTripIds(make())).toEqual(withTripIds(make()));
  });

  it('keeps an existing unused _id', () => {
    const out = withTripIds([trip({ _id: 'keep-me' })]);
    expect(out[0]._id).toBe('keep-me');
  });

  it('reassigns an existing _id that an earlier trip already uses', () => {
    const out = withTripIds([trip({ _id: 'dup' }), trip({ _id: 'dup', worker: 'w2' })]);
    expect(out[0]._id).toBe('dup');
    expect(out[1]._id).toBe('trip:w2:r2:2025-09-07');
  });

  it('does not mutate its input', () => {
    const input = [trip()];
    withTripIds(input);
    expect(input[0]._id).toBe('');
  });
});

describe('isValidTrip', () => {
  const valid = (over: Partial<Trip> = {}) => trip({ _id: 'trip:w1:r2:2025-09-07', ...over });

  it('accepts a trip with id, worker, region and start before end', () => {
    expect(isValidTrip(valid())).toBe(true);
  });

  it('rejects an empty _id, worker or region', () => {
    expect(isValidTrip(valid({ _id: '' }))).toBe(false);
    expect(isValidTrip(valid({ worker: '' }))).toBe(false);
    expect(isValidTrip(valid({ region: '' }))).toBe(false);
  });

  it('accepts a one-day trip (FI and FO on the same day)', () => {
    expect(isValidTrip(valid({ startDate: '2025-09-13', endDate: '2025-09-13' }))).toBe(true);
  });

  it('rejects start after end', () => {
    expect(isValidTrip(valid({ startDate: '2025-09-14', endDate: '2025-09-13' }))).toBe(false);
  });

  it('rejects a malformed date such as a 5-digit year', () => {
    expect(isValidTrip(valid({ endDate: '20255-09-30' }))).toBe(false);
    expect(isValidTrip(valid({ startDate: '20255-09-01', endDate: '20255-09-30' }))).toBe(false);
    expect(isValidTrip(valid({ startDate: '2025/09/01' }))).toBe(false);
    expect(isValidTrip(valid({ endDate: '' }))).toBe(false);
  });

  it('rejects null, undefined and non-object input without throwing', () => {
    expect(isValidTrip(null)).toBe(false);
    expect(isValidTrip(undefined)).toBe(false);
    expect(isValidTrip('trip' as unknown as Trip)).toBe(false);
    expect(isValidTrip(42 as unknown as Trip)).toBe(false);
  });
});
