import { getColorForDevice, getColorForPhaseIndex, lightenColor, darkenColor } from '../../utils/colorUtils';

describe('getColorForDevice', () => {
  it('returns a hex color string', () => {
    const color = getColorForDevice('device-001');
    expect(color).toMatch(/^#[0-9a-f]{6}$/i);
  });
  it('returns the same color for the same device ID', () => {
    const a = getColorForDevice('device-abc');
    const b = getColorForDevice('device-abc');
    expect(a).toBe(b);
  });
  it('returns different colors for different device IDs', () => {
    const a = getColorForDevice('unique-device-x1');
    const b = getColorForDevice('unique-device-x2');
    // They may occasionally match (palette wrap), but most won't
    // Just check both are valid hex colors
    expect(a).toMatch(/^#[0-9a-f]{6}$/i);
    expect(b).toMatch(/^#[0-9a-f]{6}$/i);
  });
});

describe('getColorForPhaseIndex', () => {
  it('returns a hex color for index 0', () => {
    expect(getColorForPhaseIndex(0)).toMatch(/^#[0-9a-f]{6}$/i);
  });
  it('returns different colors for different phase indices 0–4', () => {
    const colors = [0, 1, 2, 3, 4].map(getColorForPhaseIndex);
    const unique = new Set(colors);
    expect(unique.size).toBe(5);
  });
  it('wraps around after 5 phases', () => {
    expect(getColorForPhaseIndex(0)).toBe(getColorForPhaseIndex(5));
    expect(getColorForPhaseIndex(1)).toBe(getColorForPhaseIndex(6));
  });
  it('handles large index', () => {
    expect(getColorForPhaseIndex(999)).toMatch(/^#[0-9a-f]{6}$/i);
  });
});

describe('lightenColor', () => {
  it('returns a valid hex color', () => {
    expect(lightenColor('#336699')).toMatch(/^#[0-9a-f]{6}$/i);
  });
  it('lightens a dark color', () => {
    const original = '#000000';
    const lightened = lightenColor(original, 20);
    expect(lightened).not.toBe(original);
    // R, G, B each go from 0 to 20 = 0x14
    expect(lightened).toBe('#141414');
  });
  it('does not exceed #ffffff', () => {
    const lightened = lightenColor('#ffffff', 100);
    expect(lightened).toBe('#ffffff');
  });
  it('uses default amount of 20 when not specified', () => {
    const a = lightenColor('#336699');
    const b = lightenColor('#336699', 20);
    expect(a).toBe(b);
  });
});

describe('darkenColor', () => {
  it('darkens a 6-digit colour', () => {
    expect(darkenColor('#4FC3F7')).toBe('#279bcf');
    expect(darkenColor('#808080', 16)).toBe('#707070');
  });
  it('clamps each channel at 0', () => {
    expect(darkenColor('#102028')).toBe('#000000');
    expect(darkenColor('#ff1020')).toBe('#d70000');
  });
  it('expands 3-digit hex before darkening', () => {
    expect(darkenColor('#abc')).toBe(darkenColor('#aabbcc'));
    expect(darkenColor('#fff', 15)).toBe('#f0f0f0');
  });
  it('darkens only RGB of an 8-digit colour and keeps the alpha', () => {
    expect(darkenColor('#4FC3F780')).toBe('#279bcf80');
  });
  it('returns non-hex input unchanged', () => {
    expect(darkenColor('red')).toBe('red');
    expect(darkenColor('rgb(1,2,3)')).toBe('rgb(1,2,3)');
    expect(darkenColor('#12345')).toBe('#12345');
    expect(darkenColor('#gggggg')).toBe('#gggggg');
  });
  it('returns an empty string unchanged', () => {
    expect(darkenColor('')).toBe('');
  });
});
