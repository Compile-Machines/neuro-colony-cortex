import { useCallback, useEffect, useRef, useState } from 'react';
import { TICKS_PER_SECOND } from '../engine/constants';
import type { EngineInfo } from '../engine/engine';
import type { LiveFrame } from '../workers/protocol';
import { buildDigest, type Rates, type ReportContext, type Snapshot } from './digest';
import { type ChatMessage, listModels, type OllamaModel, streamChat } from './ollama';

export interface Report {
  id: number;
  fromTick: number;
  toTick: number;
  facts: string[];
  text: string;
  status: 'writing' | 'done' | 'error' | 'facts-only';
  error?: string;
  model?: string;
}

export type AiStatus = { state: 'checking' } | { state: 'ok'; models: OllamaModel[] } | { state: 'offline'; error: string };

const SYSTEM = `You narrate a live ant-colony simulation for the person watching it.
You receive measured facts about the last stretch of simulated time. Write one short report:
At most 5 sentences, plain text, no headings, no lists, no markdown. Pick the few numbers that matter; do not list them all.
Say what the ants are mostly doing, what changed compared with the stretch before, and,
if learning during life is on, what the shared brain seems to be learning right now
(from the pathway changes) and whether it is paying off (reward and delivery trends).
Use ONLY the facts given. Never invent numbers, causes or behaviours the facts do not show.
Call small changes small; with too little data, say it is too early to tell.
Pathway changes are a rough estimate from the weights: speak of them as tendencies, and keep each one's direction (MORE, LESS, STRONGER, WEAKER) exactly as given.
This is a simplified model, not real ants: do not make biology claims.`;

/**
 * The facts as the model sees them: raw pathway numbers left out (small models tend to recite
 * or mis-sign them; the words MORE/LESS/STRONGER/WEAKER carry the direction). The panel still
 * shows every number.
 */
const forModel = (facts: string[]) => facts.map((f) => f.replace(/ \(pathway [^)]*\)/, '')).join('\n');

const MAX_REPORTS = 30;
/** Shortest window worth a report, in ticks. */
const MIN_SPAN = 5 * TICKS_PER_SECOND;

const saved = (() => {
  try {
    return JSON.parse(localStorage.getItem('reporter') ?? '{}') as { auto?: boolean; every?: number; model?: string; open?: boolean };
  } catch {
    return {};
  }
})();

/**
 * Periodic plain-language reports on what the colony is doing and learning. The engine's
 * numbers are turned into facts here; the local AI (Ollama) only puts them into words.
 */
export function useReporter(opts: {
  frame: LiveFrame | null;
  info: EngineInfo | null;
  getGenome: () => Promise<Float32Array | null>;
  context: Omit<ReportContext, 'training'>;
  /** Background training lines; repeated only while they change. */
  training: string[];
}) {
  const [auto, setAutoState] = useState(saved.auto ?? true);
  /** Simulated seconds between automatic reports. */
  const [every, setEveryState] = useState(saved.every ?? 60);
  const [model, setModelState] = useState(saved.model ?? '');
  /** Collapsed by default; automatic reports pause while collapsed (no AI load nobody reads). */
  const [open, setOpenState] = useState(saved.open ?? false);
  const [ai, setAi] = useState<AiStatus>({ state: 'checking' });
  const [reports, setReports] = useState<Report[]>([]);
  const [busy, setBusy] = useState(false);

  const persist = (p: Partial<typeof saved>) => localStorage.setItem('reporter', JSON.stringify({ auto, every, model, open, ...p }));
  const setAuto = (v: boolean) => (setAutoState(v), persist({ auto: v }));
  const setEvery = (v: number) => (setEveryState(v), persist({ every: v }));
  const setModel = (v: string) => (setModelState(v), persist({ model: v }));
  const setOpen = (v: boolean) => {
    // Reopening starts a fresh window, so the first report is not about the hidden stretch.
    if (v && !busyRef.current) base.current = null;
    setOpenState(v);
    persist({ open: v });
  };

  const checkAi = useCallback(async () => {
    setAi({ state: 'checking' });
    try {
      const models = await listModels(AbortSignal.timeout(3000));
      if (!models.length) throw new Error('Ollama is running but has no text model. Try: ollama pull qwen2.5:7b');
      setAi({ state: 'ok', models });
      setModelState((m) => (models.some((x) => x.name === m) ? m : models[0].name));
    } catch (e) {
      setAi({ state: 'offline', error: e instanceof Error && e.name !== 'TimeoutError' && e.name !== 'TypeError' ? e.message : 'Ollama is not reachable at localhost:11434.' });
    }
  }, []);
  useEffect(() => void checkAi(), [checkAi]);

  // Latest values for the async report job.
  const latest = useRef(opts);
  latest.current = opts;
  const aiRef = useRef(ai);
  aiRef.current = ai;
  const modelRef = useRef(model);
  modelRef.current = model;

  const base = useRef<Snapshot | null>(null);
  const prevRates = useRef<Rates | null>(null);
  const lastText = useRef('');
  const lastTraining = useRef('');
  const busyRef = useRef(false);
  const nextId = useRef(1);
  const abort = useRef<AbortController | null>(null);

  const snapshot = useCallback(async (): Promise<Snapshot | null> => {
    const { frame, context, getGenome } = latest.current;
    if (!frame) return null;
    const genome = context.brainKind === 'neural' ? await getGenome() : null;
    return { tick: frame.stats.tick, stats: { ...frame.stats }, learning: { ...frame.learning }, genome };
  }, []);

  // A new world (time went backwards) starts a fresh baseline.
  const tick = opts.frame?.stats.tick ?? 0;
  useEffect(() => {
    if (!opts.frame || busyRef.current) return;
    if (!base.current || tick < base.current.tick) {
      prevRates.current = null;
      lastText.current = '';
      base.current = null;
      busyRef.current = true;
      void snapshot().then((s) => {
        base.current = s;
        busyRef.current = false;
      });
    }
  }, [tick, opts.frame, snapshot, open]);

  const report = useCallback(async (): Promise<string | null> => {
    const { info, context, training } = latest.current;
    if (busyRef.current || !info || !base.current) return 'Not ready yet.';
    if (tick - base.current.tick < MIN_SPAN) return 'Let the colony run a few simulated seconds first.';
    busyRef.current = true;
    setBusy(true);
    try {
      const cur = await snapshot();
      if (!cur || cur.tick < base.current.tick) return 'The world was rebuilt; try again.';
      const trainingKey = training.join('\n');
      const trainingLines = trainingKey !== lastTraining.current || training.some((l) => l.includes('running')) ? training : [];
      lastTraining.current = trainingKey;
      const digest = buildDigest(base.current, cur, prevRates.current, info, { ...context, training: trainingLines });
      base.current = cur;
      prevRates.current = digest.rates;

      const id = nextId.current++;
      const online = aiRef.current.state === 'ok' && modelRef.current;
      const r: Report = { id, fromTick: digest.fromTick, toTick: digest.toTick, facts: digest.facts, text: '', status: online ? 'writing' : 'facts-only', model: online ? modelRef.current : undefined };
      setReports((rs) => [r, ...rs].slice(0, MAX_REPORTS));
      if (!online) return null;

      const update = (p: Partial<Report>) => setReports((rs) => rs.map((x) => (x.id === id ? { ...x, ...p } : x)));
      const messages: ChatMessage[] = [
        { role: 'system', content: SYSTEM },
        {
          role: 'user',
          content:
            `Measured facts:\n${forModel(digest.facts)}` +
            (lastText.current ? `\n\nYour previous report (for continuity; do not repeat it):\n${lastText.current}` : ''),
        },
      ];
      abort.current = new AbortController();
      try {
        const text = await streamChat(modelRef.current, messages, (t) => update({ text: t }), abort.current.signal);
        lastText.current = text;
        update({ status: 'done', text });
      } catch (e) {
        if (e instanceof Error && e.name === 'AbortError') update({ status: 'facts-only' });
        else {
          update({ status: 'error', error: e instanceof Error ? e.message : String(e) });
          void checkAi();
        }
      }
      return null;
    } finally {
      busyRef.current = false;
      setBusy(false);
    }
  }, [tick, snapshot, checkAi]);

  // Automatic reports every `every` simulated seconds while the colony runs.
  useEffect(() => {
    if (!open || !auto || !opts.frame?.running || busyRef.current || !base.current) return;
    if (tick - base.current.tick >= every * TICKS_PER_SECOND) void report();
  }, [open, auto, every, tick, opts.frame?.running, report]);

  useEffect(() => () => abort.current?.abort(), []);

  return {
    ai,
    checkAi,
    open,
    setOpen,
    auto,
    setAuto,
    every,
    setEvery,
    model,
    setModel,
    reports,
    busy,
    report,
    clear: () => setReports([]),
    stop: () => abort.current?.abort(),
  };
}
