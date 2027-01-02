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

/**
 * The journaled input, which is JSON, with the types of the one its schema `made` again: what the two have in common is
 * taken from `made`. The rest, such as a default of the current time, keeps its journaled value, a date as a `Date`.
 */
export function restoreTypes(made: unknown, journaled: unknown): unknown {
  if (isSameInput(made, journaled)) {
    return made;
  }
  if (made instanceof Date && typeof journaled === 'string') {
    const date = new Date(journaled);
    return date.toJSON() === journaled ? date : journaled;
  }
  if (Array.isArray(made) && Array.isArray(journaled)) {
    return journaled.map((item, index) => restoreTypes(made[index], item));
  }
  if (isPlainObject(made) && isPlainObject(journaled)) {
    return Object.fromEntries(Object.entries(journaled).map(([key, value]) => [key, restoreTypes(made[key], value)]));
  }
  return journaled;
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && Object.getPrototypeOf(value) === Object.prototype;
}

/** `value` as it comes back from JSON; `undefined` when it can't be JSON (a `bigint`). */
function toJson(value: unknown): unknown {
  try {
    return JSON.parse(JSON.stringify(value));
  } catch {
    return undefined;
  }
}
