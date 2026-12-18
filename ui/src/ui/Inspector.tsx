import { JOB_NAMES } from '../engine/constants';
import type { EngineInfo } from '../engine/engine';
import { JOB_COLORS } from '../render/worldRenderer';
import type { LiveFrame } from '../workers/protocol';

const CARRY = ['nothing', 'food', 'twig', 'pebble'];

/** One neuron as a labelled bar. Signed values grow left/right from the centre. */
function Bar({ label, value, signed, color }: { label: string; value: number; signed: boolean; color: string }) {
  const v = Math.max(-1, Math.min(1, value));
  const left = signed ? (v < 0 ? 50 + v * 50 : 50) : 0;
  const width = signed ? Math.abs(v) * 50 : Math.max(0, v) * 100;
  return (
    <div className="grid grid-cols-[7.5rem_1fr_2.8rem] items-center gap-1.5 text-xs" title={label}>
      <span className="truncate text-lab-muted">{label}</span>
      <span className="relative h-2 rounded-sm bg-lab-bg">
        {signed && <span className="absolute top-0 left-1/2 h-2 w-px bg-lab-line" />}
        <span className="absolute top-0 h-2 rounded-sm" style={{ left: `${left}%`, width: `${width}%`, background: color }} />
      </span>
      <span className="text-right font-mono tabular-nums">{value.toFixed(2)}</span>
    </div>
  );
}

export function Inspector({ frame, ant, info, onClear }: { frame: LiveFrame | null; ant: number | null; info: EngineInfo | null; onClear: () => void }) {
  if (ant === null || !frame || !info) {
    return <p className="text-sm text-lab-muted">Click an ant in the world or a node in the brain to see its neurons live.</p>;
  }
  if (!frame.antAlive[ant]) {
    return (
      <p className="text-sm text-lab-muted">
        Ant #{ant} was removed. <button className="underline" onClick={onClear}>Clear</button>
      </p>
    );
  }
  const nI = info.inputNames.length, nH = info.hiddenCount, nO = info.outputNames.length;
  const job = frame.antJob[ant];
  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between">
        <span className="flex items-center gap-2 font-medium">
          <span className="inline-block size-3 rounded-full" style={{ background: JOB_COLORS[job] }} />
          Ant #{ant}: {JOB_NAMES[job]}, carrying {CARRY[frame.antCarry[ant]]}
        </span>
        <button className="text-xs text-lab-muted underline" onClick={onClear}>clear</button>
      </div>
      <div className="text-xs text-lab-muted">
        Colony neuron charge <span className="font-mono text-lab-text">{frame.potential[ant].toFixed(2)}</span>
        {frame.fired[ant] ? <span className="ml-2 font-semibold text-lab-warn">FIRED</span> : null}
      </div>
      <h3 className="text-xs font-semibold text-lab-muted uppercase">Senses (inputs)</h3>
      {info.inputNames.map((n, k) => (
        <Bar key={n} label={n} value={frame.antInputs[ant * nI + k]} signed={k === 4 || k === 5 || k === 7} color="#4fa3ff" />
      ))}
      <h3 className="text-xs font-semibold text-lab-muted uppercase">Memory (left and right halves)</h3>
      {Array.from({ length: nH }, (_, k) => (
        <Bar key={k} label={k < nH / 2 ? `left ${k + 1}` : `right ${k + 1 - nH / 2}`} value={frame.antHidden[ant * nH + k]} signed color="#c58bff" />
      ))}
      <h3 className="text-xs font-semibold text-lab-muted uppercase">Actions (outputs)</h3>
      {info.outputNames.map((n, k) => (
        <Bar key={n} label={n} value={frame.antOutputs[ant * nO + k]} signed={k === 0} color="#ffd27a" />
      ))}
      <p className="text-xs text-lab-muted">Actions other than turn and speed fire above 0.50.</p>
    </div>
  );
}
