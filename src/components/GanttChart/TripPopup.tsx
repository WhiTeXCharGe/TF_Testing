import { useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { UI } from '../../config/uiText';
import type { PlanFlexibility } from '../../types/schedule';
import type { TripView } from './workerViewModel';
import { isIsoDateString } from '../../utils/tripIds';

const POPUP_WIDTH = 252;
const POPUP_HEIGHT_ESTIMATE = 230;
const EDGE_MARGIN = 8;

export type TripFlexChoice = Extract<PlanFlexibility, 'Fixed' | 'Flexible'>;

interface Props {
  trip: TripView;
  /** Click point (viewport coordinates) the popup is anchored at. */
  x: number;
  y: number;
  workerName: string;
  regionName: string;
  readOnly: boolean;
  onSave: (startDate: string, endDate: string, flexibility: TripFlexChoice) => void;
  onDelete: (tripId: string) => void;
  onClose: () => void;
}

// Small floating editor for one trip: FI/FO dates and 固定/可変. It only
// reports what the user chose; the caller validates again and dispatches.
export function TripPopup({ trip, x, y, workerName, regionName, readOnly, onSave, onDelete, onClose }: Props) {
  const [startDate, setStartDate] = useState(trip.startDate);
  const [endDate, setEndDate] = useState(trip.endDate);
  // A stored trip with any value other than Fixed shows as 可変; an automatic
  // trip defaults to 可変.
  const [flex, setFlex] = useState<TripFlexChoice>(
    !trip.derived && trip.planFlexibility === 'Fixed' ? 'Fixed' : 'Flexible',
  );
  const ref = useRef<HTMLDivElement>(null);
  const fiInputRef = useRef<HTMLInputElement>(null);
  const closeButtonRef = useRef<HTMLButtonElement>(null);

  // Focus the first editable control (or 閉じる when read-only) on open.
  useEffect(() => {
    (readOnly ? closeButtonRef.current : fiInputRef.current)?.focus();
  }, [readOnly]);

  useEffect(() => {
    // Capture phase: React handlers that stopPropagation (assignment bars,
    // unavailable bars, trip drag zones) would otherwise hide the event from
    // a bubble-phase document listener.
    const onDocMouseDown = (ev: MouseEvent) => {
      if (ref.current && !ref.current.contains(ev.target as Node)) onClose();
    };
    const onKeyDown = (ev: KeyboardEvent) => {
      if (ev.key === 'Escape') onClose();
    };
    document.addEventListener('mousedown', onDocMouseDown, true);
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('mousedown', onDocMouseDown, true);
      document.removeEventListener('keydown', onKeyDown);
    };
  }, [onClose]);

  const valid = isIsoDateString(startDate) && isIsoDateString(endDate) && startDate <= endDate;

  const left = Math.max(EDGE_MARGIN, Math.min(x, window.innerWidth - POPUP_WIDTH - EDGE_MARGIN));
  const top = Math.max(EDGE_MARGIN, Math.min(y, window.innerHeight - POPUP_HEIGHT_ESTIMATE - EDGE_MARGIN));

  const toggleButton = (value: TripFlexChoice, label: string) => (
    <button
      type="button"
      aria-pressed={flex === value}
      disabled={readOnly}
      onClick={() => setFlex(value)}
      style={{
        flex: 1,
        padding: '3px 0',
        fontSize: 12,
        border: '1px solid #90a4b8',
        borderRadius: value === 'Fixed' ? '4px 0 0 4px' : '0 4px 4px 0',
        background: flex === value ? '#1565c0' : '#ffffff',
        color: flex === value ? '#ffffff' : '#30455e',
        cursor: readOnly ? 'default' : 'pointer',
        opacity: readOnly && flex !== value ? 0.6 : 1,
      }}
    >
      {label}
    </button>
  );

  const buttonStyle: React.CSSProperties = {
    padding: '3px 10px',
    fontSize: 12,
    border: '1px solid #90a4b8',
    borderRadius: 4,
    background: '#ffffff',
    color: '#30455e',
    cursor: 'pointer',
  };

  return createPortal(
    <div
      ref={ref}
      role="dialog"
      aria-label={UI.tripPopupAriaLabel}
      data-testid="trip-popup"
      onContextMenu={e => e.preventDefault()}
      style={{
        position: 'fixed',
        left,
        top,
        width: POPUP_WIDTH,
        zIndex: 2000,
        boxSizing: 'border-box',
        padding: 10,
        border: '1px solid #c6d3e2',
        borderRadius: 6,
        background: '#ffffff',
        boxShadow: '0 8px 18px rgba(0,0,0,0.18)',
        fontFamily: 'Meiryo, sans-serif',
        fontSize: 12,
        color: '#25384f',
      }}
    >
      <div style={{ fontWeight: 700, marginBottom: 8, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
        {workerName} {regionName}
      </div>
      <label style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 6 }}>
        <span>{UI.tripPopupFiLabel}</span>
        <input
          ref={fiInputRef}
          type="date"
          min="0001-01-01"
          max="9999-12-31"
          value={startDate}
          disabled={readOnly}
          onChange={e => setStartDate(e.target.value)}
        />
      </label>
      <label style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 6 }}>
        <span>{UI.tripPopupFoLabel}</span>
        <input
          type="date"
          min="0001-01-01"
          max="9999-12-31"
          value={endDate}
          disabled={readOnly}
          onChange={e => setEndDate(e.target.value)}
        />
      </label>
      <div style={{ display: 'flex', marginBottom: 6 }}>
        {toggleButton('Fixed', UI.tripFixedLabel)}
        {toggleButton('Flexible', UI.tripFlexibleLabel)}
      </div>
      {!readOnly && !valid && (
        <div role="alert" style={{ color: '#c62828', fontSize: 11, marginBottom: 6 }}>
          {UI.tripPopupRangeError}
        </div>
      )}
      <div style={{ display: 'flex', gap: 6, justifyContent: 'flex-end' }}>
        {readOnly ? (
          <button ref={closeButtonRef} type="button" onClick={onClose} style={buttonStyle}>{UI.tripPopupClose}</button>
        ) : (
          <>
            {!trip.derived && (
              <button
                type="button"
                onClick={() => onDelete(trip._id)}
                style={{ ...buttonStyle, marginRight: 'auto', color: '#c62828', borderColor: '#e57373' }}
              >
                {UI.tripPopupDelete}
              </button>
            )}
            <button type="button" onClick={onClose} style={buttonStyle}>{UI.tripPopupCancel}</button>
            <button
              type="button"
              disabled={!valid}
              onClick={() => { if (valid) onSave(startDate, endDate, flex); }}
              style={{
                ...buttonStyle,
                background: valid ? '#1565c0' : '#e0e6ed',
                color: valid ? '#ffffff' : '#8a9aac',
                borderColor: valid ? '#1565c0' : '#c6d3e2',
                cursor: valid ? 'pointer' : 'not-allowed',
              }}
            >
              {UI.tripPopupOk}
            </button>
          </>
        )}
      </div>
    </div>,
    document.body,
  );
}
