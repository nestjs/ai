import { isDeepEqualData } from 'ai';
import type { AiToolCall } from '../interfaces/ai-result.interface.js';

/** What a schema got, by what it made of it. */
const originals = new WeakMap<object, unknown>();

/** The input of a tool call before its schema transformed it. */
export type OriginalInput = Pick<AiToolCall, 'toolCallId' | 'input'>;

export function keepOriginal(value: unknown, original: unknown): void {
  if (typeof value === 'object' && value !== null) {
    originals.set(value, original);
  }
}

/** The original inputs of the calls whose input changes when it is stored as JSON: a `Date` becomes a string. */
export function originalInputs(calls: readonly AiToolCall[]): OriginalInput[] {
  return calls.flatMap(({ toolCallId, input }) => {
    const original = originals.get(input as object);
    return original === undefined || isDeepEqualData(input, toJson(input)) ? [] : [{ toolCallId, input: original }];
  });
}

/** Whether two inputs are the same, or are once they are stored as JSON. */
export function isSameInput(a: unknown, b: unknown): boolean {
  const json = toJson(a);
  return isDeepEqualData(a, b) || (json !== undefined && isDeepEqualData(json, toJson(b)));
}

/** `value` as it comes back from JSON; `undefined` when it can't be JSON (a `bigint`). */
function toJson(value: unknown): unknown {
  try {
    return JSON.parse(JSON.stringify(value));
  } catch {
    return undefined;
  }
}
