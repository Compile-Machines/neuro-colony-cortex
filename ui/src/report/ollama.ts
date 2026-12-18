/** Minimal client for a local Ollama server (http://localhost:11434). Nothing leaves the machine. */
export const OLLAMA_URL = 'http://localhost:11434';

export interface OllamaModel {
  name: string;
  size: number;
}

/** Models that can write text (embedding-only models are left out). Throws if Ollama is not running. */
export async function listModels(signal?: AbortSignal): Promise<OllamaModel[]> {
  const r = await fetch(`${OLLAMA_URL}/api/tags`, { signal });
  if (!r.ok) throw new Error(`Ollama answered ${r.status}`);
  const j = (await r.json()) as { models?: { name: string; size: number; capabilities?: string[] }[] };
  return (j.models ?? [])
    .filter((m) => (m.capabilities ? m.capabilities.includes('completion') : !/embed|bge/i.test(m.name)))
    .map((m) => ({ name: m.name, size: m.size }))
    // Largest first: bigger models word the reports more faithfully; smaller ones are faster.
    .sort((a, b) => b.size - a.size);
}

export interface ChatMessage {
  role: 'system' | 'user' | 'assistant';
  content: string;
}

/** Streams a chat reply; onText gets the whole text so far after every piece. Returns the full text. */
export async function streamChat(model: string, messages: ChatMessage[], onText: (text: string) => void, signal?: AbortSignal): Promise<string> {
  const r = await fetch(`${OLLAMA_URL}/api/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ model, messages, stream: true, options: { temperature: 0.3, num_predict: 320 } }),
    signal,
  });
  if (!r.ok || !r.body) throw new Error(`Ollama answered ${r.status}: ${await r.text().catch(() => '')}`);
  const reader = r.body.getReader();
  const dec = new TextDecoder();
  let buf = '';
  let text = '';
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let nl: number;
    while ((nl = buf.indexOf('\n')) >= 0) {
      const line = buf.slice(0, nl).trim();
      buf = buf.slice(nl + 1);
      if (!line) continue;
      const msg = JSON.parse(line) as { message?: { content?: string }; error?: string };
      if (msg.error) throw new Error(msg.error);
      if (msg.message?.content) {
        text += msg.message.content;
        onText(text);
      }
    }
  }
  return text;
}
