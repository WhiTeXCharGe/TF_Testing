import type { ScheduleData } from '../../types/schedule';
import type { EnvConfig } from '../../types/envConfig';
import { parseScheduleYaml, parseEnvConfigYaml, stringifyScheduleYaml, stringifyEnvConfigYaml } from '../../services/yamlService';

// ── Minimal valid YAML fixtures ────────────────────────────────────────────────

const SCHEDULE_YAML = `
schedule:
  plan_range:
    start_date: "2025-09-01"
    end_date: "2025-09-30"
  workflow_task_list:
    - id: wt001
      name: "Module A"
      workflow: wf_standard
      fab: fab_osaka
      phase_task_list:
        - id: wt001_p0
          name: "Setup"
          phase: p1
          start_date: "2025-09-01"
          end_date: "2025-09-15"
          operation_task_list:
            - id: wt001_p0_o0
              name: "Heavy"
              operation: p1o1
              workload_hours: 240
              recommends_worker_min: 2
              recommends_worker_max: 3
  assignment_list:
    - worker: w001
      operation_task: wt001_p0_o0
      start_date: "2025-09-01"
      end_date: "2025-09-05"
      plan_flexibility: Flexible
      work_date_list:
        - date: "2025-09-01"
          hour: 8
        - date: "2025-09-02"
          hour: 8
`;

const ENV_CONFIG_YAML = `
environment:
  workflow_list:
    - id: wf_standard
      name: Standard Workflow
      phase_list:
        - id: p1
          name: Module Setup
          operation_list:
            - id: p1o1
              name: Heavy
              work_hours: [8, 10, 12]
              workload_hours: 240
              min_worker_num: 2
              max_worker_num: 3
    - id: wf_misc
      name: Other Work
      phase_list: []
  fab_list:
    - id: fab_osaka
      name: Osaka Fab
      region: region_kansai
  region_list:
    - id: region_kansai
      name: Kansai
  customer_company_list: []
  worker_company_list:
    - id: co001
      name: TechCorp
      unavailable_dates: []
  worker_list:
    - id: w001
      name: Tanaka Taro
      worker_company: co001
      unavailable_dates: []
  transited_day_map: []
`;

// ── parseScheduleYaml ─────────────────────────────────────────────────────────

describe('parseScheduleYaml', () => {
  it('parses plan range correctly', () => {
    const schedule = parseScheduleYaml(SCHEDULE_YAML);
    expect(schedule.planRange.startDate).toBe('2025-09-01');
    expect(schedule.planRange.endDate).toBe('2025-09-30');
  });

  it('parses workflowTaskList', () => {
    const schedule = parseScheduleYaml(SCHEDULE_YAML);
    expect(schedule.workflowTaskList).toHaveLength(1);
    expect(schedule.workflowTaskList[0].id).toBe('wt001');
    expect(schedule.workflowTaskList[0].name).toBe('Module A');
    expect(schedule.workflowTaskList[0].fab).toBe('fab_osaka');
  });

  it('parses phaseTaskList within workflowTask', () => {
    const schedule = parseScheduleYaml(SCHEDULE_YAML);
    const phases = schedule.workflowTaskList[0].phaseTaskList;
    expect(phases).toHaveLength(1);
    expect(phases[0].id).toBe('wt001_p0');
    expect(phases[0].startDate).toBe('2025-09-01');
    expect(phases[0].endDate).toBe('2025-09-15');
  });

  it('parses operationTaskList workloadHours', () => {
    const schedule = parseScheduleYaml(SCHEDULE_YAML);
    const op = schedule.workflowTaskList[0].phaseTaskList[0].operationTaskList[0];
    expect(op.workloadHours).toBe(240);
    expect(op.recommendsWorkerMin).toBe(2);
    expect(op.recommendsWorkerMax).toBe(3);
  });

  it('parses assignmentList', () => {
    const schedule = parseScheduleYaml(SCHEDULE_YAML);
    expect(schedule.assignmentList).toHaveLength(1);
    const a = schedule.assignmentList[0];
    expect(a.worker).toBe('w001');
    expect(a.operationTask).toBe('wt001_p0_o0');
    expect(a.startDate).toBe('2025-09-01');
    expect(a.endDate).toBe('2025-09-05');
    expect(a.planFlexibility).toBe('Flexible');
  });

  it('parses workDateList inside assignment', () => {
    const schedule = parseScheduleYaml(SCHEDULE_YAML);
    const wdl = schedule.assignmentList[0].workDateList;
    expect(wdl).toHaveLength(2);
    expect(wdl[0].date).toBe('2025-09-01');
    expect(wdl[0].hour).toBe(8);
  });
});

// ── parseEnvConfigYaml ────────────────────────────────────────────────────────

describe('parseEnvConfigYaml', () => {
  it('parses workflowList', () => {
    const env = parseEnvConfigYaml(ENV_CONFIG_YAML);
    expect(env.workflowList).toHaveLength(2);
    expect(env.workflowList[0].id).toBe('wf_standard');
    expect(env.workflowList[1].id).toBe('wf_misc');
  });

  it('parses phaseList and operationList', () => {
    const env = parseEnvConfigYaml(ENV_CONFIG_YAML);
    const op = env.workflowList[0].phaseList[0].operationList[0];
    expect(op.id).toBe('p1o1');
    expect(op.workHours).toEqual([8, 10, 12]);
    expect(op.workloadHours).toBe(240);
    expect(op.minWorkerNum).toBe(2);
    expect(op.maxWorkerNum).toBe(3);
  });

  it('wf_misc has empty phaseList', () => {
    const env = parseEnvConfigYaml(ENV_CONFIG_YAML);
    const misc = env.workflowList.find(w => w.id === 'wf_misc')!;
    expect(misc.phaseList).toHaveLength(0);
  });

  it('parses fabList', () => {
    const env = parseEnvConfigYaml(ENV_CONFIG_YAML);
    expect(env.fabList).toHaveLength(1);
    expect(env.fabList[0].id).toBe('fab_osaka');
    expect(env.fabList[0].region).toBe('region_kansai');
  });

  it('parses regionList', () => {
    const env = parseEnvConfigYaml(ENV_CONFIG_YAML);
    expect(env.regionList).toHaveLength(1);
    expect(env.regionList[0].id).toBe('region_kansai');
    expect(env.regionList[0].name).toBe('Kansai');
  });

  it('parses workerList', () => {
    const env = parseEnvConfigYaml(ENV_CONFIG_YAML);
    expect(env.workerList).toHaveLength(1);
    expect(env.workerList[0].id).toBe('w001');
    expect(env.workerList[0].workerCompany).toBe('co001');
  });
});

// ── stringifyScheduleYaml round-trip ─────────────────────────────────────────

describe('misc_task_list no longer carries a workflow', () => {
  const withMisc = `
schedule:
  plan_range:
    start_date: 2025/09/01
    end_date: 2025/09/30
  workflow_task_list: []
  misc_task_list:
  - id: misc_2
    name: VISA
    description:
    workflow: wf_misc
    region: r1
    color_code: 7B68EE
  assignment_list: []
`;

  it('drops a legacy workflow value when saving, keeping region and color_code', () => {
    const out = stringifyScheduleYaml(parseScheduleYaml(withMisc));
    const miscSection = out.slice(out.indexOf('misc_task_list:'), out.indexOf('assignment_list:'));
    expect(miscSection).toContain('id: misc_2');
    expect(miscSection).toContain('region: r1');
    expect(miscSection).toContain('color_code: 7B68EE');
    expect(miscSection).not.toMatch(/workflow:/);
  });

  it('does not set workflow on a parsed misc task', () => {
    expect(parseScheduleYaml(withMisc).workflowTaskList[0].workflow).toBeUndefined();
  });

  it('still writes workflow for regular workflow_task_list entries', () => {
    const out = stringifyScheduleYaml(parseScheduleYaml(SCHEDULE_YAML));
    expect(out).toMatch(/workflow: wf_standard/);
  });
});

describe('stringifyScheduleYaml round-trip', () => {
  it('re-parses to the same plan range', () => {
    const original = parseScheduleYaml(SCHEDULE_YAML);
    const yaml = stringifyScheduleYaml(original);
    const roundTripped = parseScheduleYaml(yaml);
    expect(roundTripped.planRange).toEqual(original.planRange);
  });

  it('re-parses with same number of assignments', () => {
    const original = parseScheduleYaml(SCHEDULE_YAML);
    const yaml = stringifyScheduleYaml(original);
    const roundTripped = parseScheduleYaml(yaml);
    expect(roundTripped.assignmentList).toHaveLength(original.assignmentList.length);
  });
});

// ── trip_list read/write ───────────────────────────────────────────────────────

const TRIP_HEAD = `
schedule:
  plan_range:
    start_date: 2025/09/01
    end_date: 2025/10/31
  workflow_task_list: []
  misc_task_list: []
  assignment_list: []
`;

// Trimmed excerpt of Timefold/work/output/result_Schedule_5module.yaml
const TRIP_EXCERPT_YAML = `${TRIP_HEAD.trimEnd()}
  trip_list:
  - worker: w1
    trips:
    - start_date: 2025/09/07
      end_date: 2025/09/13
      region: r2
      plan_flexibility: Flexible
      description: ''
  - worker: w10
    trips:
    - start_date: 2025/09/07
      end_date: 2025/09/13
      region: r2
      plan_flexibility: Flexible
      description: ''
    - start_date: 2025/09/21
      end_date: 2025/10/04
      region: r1
      plan_flexibility: Flexible
      description: ''
    - start_date: 2025/10/06
      end_date: 2025/10/11
      region: r2
      plan_flexibility: Fixed
      description: ''
  - worker: w11
    trips:
    - start_date: 2025/08/31
      end_date: 2025/09/10
      region: r2
      plan_flexibility: Flexible
      description: ''
    - start_date: 2025/09/25
      end_date: 2025/10/04
      region: r2
      plan_flexibility: Flexible
      description: ''
  - worker: w12
    trips:
    - start_date: 2025/09/03
      end_date: 2025/09/11
      region: r2
      plan_flexibility: Flexible
      description: ''
`;

describe('trip_list parsing', () => {
  it('leaves tripList undefined when there is no trip_list (or it is empty)', () => {
    expect(parseScheduleYaml(TRIP_HEAD).tripList).toBeUndefined();
    expect(parseScheduleYaml(`${TRIP_HEAD.trimEnd()}\n  trip_list: []\n`).tripList).toBeUndefined();
    expect('tripList' in parseScheduleYaml(TRIP_HEAD)).toBe(false);
  });

  it('reads the nested form with normalized dates, flexibility and deterministic ids', () => {
    const trips = parseScheduleYaml(TRIP_EXCERPT_YAML).tripList!;
    expect(trips).toHaveLength(7);
    expect(trips[0]).toEqual({
      _id: 'trip:w1:r2:2025-09-07',
      worker: 'w1',
      startDate: '2025-09-07',
      endDate: '2025-09-13',
      region: 'r2',
      planFlexibility: 'Flexible',
      description: '',
    });
    const w10 = trips.filter(t => t.worker === 'w10');
    expect(w10.map(t => [t.startDate, t.endDate, t.region, t.planFlexibility])).toEqual([
      ['2025-09-07', '2025-09-13', 'r2', 'Flexible'],
      ['2025-09-21', '2025-10-04', 'r1', 'Flexible'],
      ['2025-10-06', '2025-10-11', 'r2', 'Fixed'],
    ]);
    expect(new Set(trips.map(t => t._id)).size).toBe(trips.length);
  });

  it('accepts the flat form (worker on each item) and `flexibility` as a fallback key', () => {
    const yamlText = `${TRIP_HEAD.trimEnd()}
  trip_list:
  - worker: w1
    start_date: 2025/09/07
    end_date: 2025/09/13
    region: r2
    flexibility: fixed
  - worker: w2
    start_date: 2025/09/08
    end_date: 2025/09/12
    region: r1
    plan_flexibility: Reluctant
`;
    const trips = parseScheduleYaml(yamlText).tripList!;
    expect(trips.map(t => [t.worker, t.planFlexibility, t.description])).toEqual([
      ['w1', 'Fixed', undefined],
      ['w2', 'Flexible', undefined], // 'Reluctant' is not allowed for trips
    ]);
  });

  it('skips trips with a missing field, an unparseable date, or start after end', () => {
    const yamlText = `${TRIP_HEAD.trimEnd()}
  trip_list:
  - worker: w1
    trips:
    - start_date: 2025/09/07
      end_date: 2025/09/13
      region: r2
    - end_date: 2025/09/13
      region: r2
    - start_date: 2025/09/07
      region: r2
    - start_date: 2025/09/07
      end_date: 2025/09/13
    - start_date: not-a-date
      end_date: 2025/09/13
      region: r2
    - start_date: 2025/09/20
      end_date: 2025/09/13
      region: r2
  - trips:
    - start_date: 2025/09/07
      end_date: 2025/09/13
      region: r2
`;
    const trips = parseScheduleYaml(yamlText).tripList!;
    expect(trips).toHaveLength(1);
    expect(trips[0].startDate).toBe('2025-09-07');
  });

  it('reads dates written unquoted with dashes (js-yaml loads them as Date objects)', () => {
    const yamlText = `${TRIP_HEAD.trimEnd()}
  trip_list:
  - worker: w1
    trips:
    - start_date: 2025-09-07
      end_date: 2025-09-13
      region: r2
      plan_flexibility: Fixed
`;
    const trips = parseScheduleYaml(yamlText).tripList!;
    expect(trips).toHaveLength(1);
    expect(trips[0]).toMatchObject({
      worker: 'w1',
      startDate: '2025-09-07',
      endDate: '2025-09-13',
      region: 'r2',
      planFlexibility: 'Fixed',
    });
  });

  it('leaves tripList undefined when every trip is skipped', () => {
    const yamlText = `${TRIP_HEAD.trimEnd()}
  trip_list:
  - worker: w1
    trips:
    - start_date: 2025/09/20
      end_date: 2025/09/13
      region: r2
`;
    expect(parseScheduleYaml(yamlText).tripList).toBeUndefined();
  });

  it('groups by worker in first-seen order and sorts by start date within a worker', () => {
    const yamlText = `${TRIP_HEAD.trimEnd()}
  trip_list:
  - worker: w2
    trips:
    - start_date: 2025/10/01
      end_date: 2025/10/05
      region: r1
    - start_date: 2025/09/01
      end_date: 2025/09/05
      region: r1
  - worker: w1
    trips:
    - start_date: 2025/09/10
      end_date: 2025/09/15
      region: r1
  - worker: w2
    trips:
    - start_date: 2025/09/20
      end_date: 2025/09/25
      region: r1
`;
    const trips = parseScheduleYaml(yamlText).tripList!;
    expect(trips.map(t => `${t.worker}:${t.startDate}`)).toEqual([
      'w2:2025-09-01', 'w2:2025-09-20', 'w2:2025-10-01', 'w1:2025-09-10',
    ]);
  });

  it('gives clashing trips (same worker/region/start) distinct ~N ids', () => {
    const yamlText = `${TRIP_HEAD.trimEnd()}
  trip_list:
  - worker: w1
    trips:
    - start_date: 2025/09/07
      end_date: 2025/09/13
      region: r2
    - start_date: 2025/09/07
      end_date: 2025/09/20
      region: r2
`;
    const trips = parseScheduleYaml(yamlText).tripList!;
    expect(trips.map(t => t._id)).toEqual(['trip:w1:r2:2025-09-07', 'trip:w1:r2:2025-09-07~2']);
  });
});

describe('trip_list stringify', () => {
  it('keeps a one-day trip through load and save', () => {
    const yamlText = `${TRIP_HEAD.trimEnd()}
  trip_list:
  - worker: w1
    trips:
    - start_date: 2025/09/13
      end_date: 2025/09/13
      region: r2
      plan_flexibility: Fixed
`;
    const loaded = parseScheduleYaml(yamlText);
    expect(loaded.tripList).toHaveLength(1);
    const again = parseScheduleYaml(stringifyScheduleYaml(loaded)).tripList!;
    expect(again).toEqual(loaded.tripList);
    expect(again[0]).toMatchObject({ startDate: '2025-09-13', endDate: '2025-09-13', planFlexibility: 'Fixed' });
  });

  it('omits trip_list when there are no trips', () => {
    expect(stringifyScheduleYaml(parseScheduleYaml(TRIP_HEAD))).not.toMatch(/trip_list/);
    const withEmpty = { ...parseScheduleYaml(TRIP_HEAD), tripList: [] };
    expect(stringifyScheduleYaml(withEmpty)).not.toMatch(/trip_list/);
  });

  it('writes per-worker trips after assignment_list, never writing _id', () => {
    const out = stringifyScheduleYaml(parseScheduleYaml(TRIP_EXCERPT_YAML));
    expect(out.indexOf('trip_list:')).toBeGreaterThan(out.indexOf('assignment_list:'));
    expect(out).toContain(
      '  trip_list:\n' +
      '  - worker: w1\n' +
      '    trips:\n' +
      '    - start_date: 2025/09/07\n' +
      '      end_date: 2025/09/13\n' +
      '      region: r2\n' +
      '      plan_flexibility: Flexible\n' +
      '      description: ""\n',
    );
    expect(out).not.toMatch(/_id/);
    expect(out).not.toMatch(/trip:w1/);
  });

  it('round-trips the 5module excerpt (including a worker with 3 trips)', () => {
    const original = parseScheduleYaml(TRIP_EXCERPT_YAML);
    const reparsed = parseScheduleYaml(stringifyScheduleYaml(original));
    expect(reparsed.tripList).toEqual(original.tripList);
  });

  it('groups trips by worker (first-seen order) and orders them by start date on write', () => {
    const data = parseScheduleYaml(TRIP_HEAD);
    data.tripList = [
      { _id: 'a', worker: 'w2', startDate: '2025-10-01', endDate: '2025-10-05', region: 'r1', planFlexibility: 'Flexible', description: 'late' },
      { _id: 'b', worker: 'w1', startDate: '2025-09-10', endDate: '2025-09-15', region: 'r1', planFlexibility: 'Fixed' },
      { _id: 'c', worker: 'w2', startDate: '2025-09-01', endDate: '2025-09-05', region: 'r1', planFlexibility: 'Flexible' },
    ];
    const out = stringifyScheduleYaml(data);
    expect(out.indexOf('worker: w2')).toBeLessThan(out.indexOf('worker: w1'));
    const reparsed = parseScheduleYaml(out).tripList!;
    expect(reparsed.map(t => `${t.worker}:${t.startDate}:${t.planFlexibility}`)).toEqual([
      'w2:2025-09-01:Flexible', 'w2:2025-10-01:Flexible', 'w1:2025-09-10:Fixed',
    ]);
    expect(reparsed[1].description).toBe('late');
  });
});

// ── stringifyEnvConfigYaml round-trip — regression test for fields silently
// dropped on save: fab/region/customerCompany/workerCompany unavailableDates
// and region's maxStayOn/maxAnnualStay/stayOffInterval were never written out
// at all (so they defaulted back to [] / 0 on the next load), and
// unavailable_dates single.days survived a save→reload as YYYY/MM/DD instead
// of the app's internal YYYY-MM-DD, silently breaking every date comparison
// downstream (isWeeklyDate, the unavailable-date bar, etc).

describe('stringifyEnvConfigYaml round-trip', () => {
  const richEnv = () => {
    const env = parseEnvConfigYaml(ENV_CONFIG_YAML);
    env.fabList[0].unavailableDates = [{ single: { days: ['2026-01-01'] } }];
    env.regionList[0] = {
      ...env.regionList[0],
      maxStayOn: 30, maxAnnualStay: 180, stayOffInterval: 7,
      unavailableDates: [{ weekly: { weekdays: ['sunday'] } }],
    };
    env.customerCompanyList = [{ id: 'cust1', name: 'Cust1', unavailableDates: [{ single: { days: ['2026-02-01'] } }] }];
    env.workerCompanyList[0].unavailableDates = [{ single: { days: ['2026-03-01'] } }];
    env.workerList[0].affinity = ['w2', 'w3'];
    env.workerList[0].unavailableDates = [
      { weekly: { weekdays: ['sunday'] } },
      { single: { days: ['2026-04-01', '2026-04-02'] } },
    ];
    env.affinityTagList = [{ id: 'wct1', weight: 2 }, { id: 'a3', weight: -1 }];
    return env;
  };

  it('round-trips the affinity_tag list (tag definitions, distinct from a worker\'s own affinity references)', () => {
    const roundTripped = parseEnvConfigYaml(stringifyEnvConfigYaml(richEnv()));
    expect(roundTripped.affinityTagList).toEqual([{ id: 'wct1', weight: 2 }, { id: 'a3', weight: -1 }]);
  });

  it('omits affinity_tag entirely when the source EnvConfig never had it', () => {
    const env = parseEnvConfigYaml(ENV_CONFIG_YAML); // no affinity_tag in the fixture
    expect(env.affinityTagList).toBeUndefined();
    const yamlOut = stringifyEnvConfigYaml(env);
    expect(yamlOut).not.toMatch(/affinity_tag/);
  });

  it('round-trips fab unavailableDates', () => {
    const roundTripped = parseEnvConfigYaml(stringifyEnvConfigYaml(richEnv()));
    expect(roundTripped.fabList[0].unavailableDates).toEqual([{ single: { days: ['2026-01-01'] } }]);
  });

  it('round-trips region maxStayOn/maxAnnualStay/stayOffInterval and unavailableDates', () => {
    const roundTripped = parseEnvConfigYaml(stringifyEnvConfigYaml(richEnv()));
    expect(roundTripped.regionList[0]).toMatchObject({
      maxStayOn: 30, maxAnnualStay: 180, stayOffInterval: 7,
      unavailableDates: [{ weekly: { weekdays: ['sunday'] } }],
    });
  });

  it('round-trips customerCompany unavailableDates', () => {
    const roundTripped = parseEnvConfigYaml(stringifyEnvConfigYaml(richEnv()));
    expect(roundTripped.customerCompanyList[0].unavailableDates).toEqual([{ single: { days: ['2026-02-01'] } }]);
  });

  it('round-trips workerCompany unavailableDates', () => {
    const roundTripped = parseEnvConfigYaml(stringifyEnvConfigYaml(richEnv()));
    expect(roundTripped.workerCompanyList[0].unavailableDates).toEqual([{ single: { days: ['2026-03-01'] } }]);
  });

  it('round-trips worker affinity', () => {
    const roundTripped = parseEnvConfigYaml(stringifyEnvConfigYaml(richEnv()));
    expect(roundTripped.workerList[0].affinity).toEqual(['w2', 'w3']);
  });

  it('round-trips an operation required_skill_level, which used to be silently dropped on save', () => {
    const env = richEnv();
    env.workflowList[0].phaseList[0].operationList[0].requiredSkillLevel = 3;
    const roundTripped = parseEnvConfigYaml(stringifyEnvConfigYaml(env));
    expect(roundTripped.workflowList[0].phaseList[0].operationList[0].requiredSkillLevel).toBe(3);
  });

  it('keeps unavailable_dates single.days in internal YYYY-MM-DD format after a round trip, not YYYY/MM/DD', () => {
    const roundTripped = parseEnvConfigYaml(stringifyEnvConfigYaml(richEnv()));
    const workerDays = roundTripped.workerList[0].unavailableDates.find(d => d.single)?.single?.days;
    expect(workerDays).toEqual(['2026-04-01', '2026-04-02']);
  });

  it('does a full deep-equal round trip with every list populated', () => {
    const env = richEnv();
    const roundTripped = parseEnvConfigYaml(stringifyEnvConfigYaml(env));
    expect(roundTripped).toEqual(env);
  });
});

// ── ys() quoting edge cases — regression test for the "-" / "," bug ─────────
// Bug: description/name fields whose value was exactly "-" or "," (used as
// N/A-style placeholders) got written back out unquoted on save, producing
// invalid YAML that failed to parse on the next load.

describe('ys() quoting edge cases (schedule round-trip)', () => {
  const roundTripDescription = (value: string) => {
    const original = parseScheduleYaml(SCHEDULE_YAML);
    original.workflowTaskList[0].description = value;
    const yaml = stringifyScheduleYaml(original);
    const roundTripped = parseScheduleYaml(yaml);
    return roundTripped.workflowTaskList[0].description;
  };

  it('round-trips a task description of "-"', () => {
    expect(roundTripDescription('-')).toBe('-');
  });

  it('round-trips a task description of ","', () => {
    expect(roundTripDescription(',')).toBe(',');
  });

  it('round-trips a task description of "?"', () => {
    expect(roundTripDescription('?')).toBe('?');
  });

  it('round-trips a numeric-looking description "-1" as a string, not a number', () => {
    const result = roundTripDescription('-1');
    expect(typeof result).toBe('string');
    expect(result).toBe('-1');
  });

  it('round-trips a numeric-looking description "007" as a string', () => {
    const result = roundTripDescription('007');
    expect(typeof result).toBe('string');
    expect(result).toBe('007');
  });

  it('round-trips a date-looking description "2025-09-01" as a string, not a Date', () => {
    const result = roundTripDescription('2025-09-01');
    expect(typeof result).toBe('string');
    expect(result).toBe('2025-09-01');
  });

  it('leaves a normal placeholder value "N/A" unquoted-safe and unchanged', () => {
    expect(roundTripDescription('N/A')).toBe('N/A');
  });
});

describe('ys() quoting edge cases (envConfig round-trip)', () => {
  it('round-trips a worker 備考 field of "-"', () => {
    const env = parseEnvConfigYaml(ENV_CONFIG_YAML);
    env.workerList[0].description = { '備考': '-' };
    const yaml = stringifyEnvConfigYaml(env);
    const roundTripped = parseEnvConfigYaml(yaml);
    expect(roundTripped.workerList[0].description?.['備考']).toBe('-');
  });

  it('round-trips a worker 業務形態 field of ","', () => {
    const env = parseEnvConfigYaml(ENV_CONFIG_YAML);
    env.workerList[0].description = { '業務形態': ',' };
    const yaml = stringifyEnvConfigYaml(env);
    const roundTripped = parseEnvConfigYaml(yaml);
    expect(roundTripped.workerList[0].description?.['業務形態']).toBe(',');
  });
});

describe('trip_list stringify with envConfig (stored + automatic trips)', () => {
  const env = {
    workflowList: [],
    fabList: [{ id: 'fabA', region: 'r1', unavailableDates: [] }],
    regionList: [{ id: 'r1', stayOffInterval: 3, unavailableDates: [] }],
    customerCompanyList: [],
    workerCompanyList: [],
    workerList: [{ id: 'w1', unavailableDates: [] }],
    transiteDayMap: [],
  } as unknown as EnvConfig;

  const withTask = (): ScheduleData => ({
    planRange: { startDate: '2025-09-01', endDate: '2025-09-30' },
    workflowTaskList: [{
      id: 'tA', fab: 'fabA',
      phaseTaskList: [{
        id: 'tA-p', phase: 'ph', startDate: '2025-09-01', endDate: '2025-09-30',
        operationTaskList: [{ id: 'tA-op', operation: 'o', workloadHours: 8 }],
      }],
    }],
    assignmentList: [
      { _id: 'a1', worker: 'w1', operationTask: 'tA-op', startDate: '2025-09-10', endDate: '2025-09-12', planFlexibility: 'Flexible', workDateList: [] },
    ],
  });

  it('writes a derived trip_list (as Flexible) for tasks no stored trip covers', () => {
    const out = stringifyScheduleYaml(withTask(), env);
    expect(out).toContain(
      '  trip_list:\n' +
      '  - worker: w1\n' +
      '    trips:\n' +
      '    - start_date: 2025/09/09\n' +
      '      end_date: 2025/09/13\n' +
      '      region: r1\n' +
      '      plan_flexibility: Flexible\n',
    );
    expect(out).not.toMatch(/auto:/);
    // Without envConfig only stored trips are written.
    expect(stringifyScheduleYaml(withTask())).not.toMatch(/trip_list/);
  });

  it('writes a stored trip unchanged and derives nothing for the days it covers', () => {
    const data = withTask();
    data.tripList = [{ _id: 'trip:w1:r1:2025-09-01', worker: 'w1', startDate: '2025-09-01', endDate: '2025-09-20', region: 'r1', planFlexibility: 'Fixed', description: 'keep' }];
    const out = stringifyScheduleYaml(data, env);
    const reparsed = parseScheduleYaml(out).tripList!;
    expect(reparsed).toHaveLength(1);
    expect(reparsed[0]).toMatchObject({ worker: 'w1', startDate: '2025-09-01', endDate: '2025-09-20', region: 'r1', planFlexibility: 'Fixed', description: 'keep' });
  });

  it('writes no trip_list when there are no trips and no tasks', () => {
    const empty: ScheduleData = { planRange: { startDate: '2025-09-01', endDate: '2025-09-30' }, workflowTaskList: [], assignmentList: [] };
    expect(stringifyScheduleYaml(empty, env)).not.toMatch(/trip_list/);
  });
});
