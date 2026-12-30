import type { ToolModelMessage } from 'ai';
import type { AiToolResult } from '../interfaces/ai-result.interface.js';

/** The results of tool calls as the tool message the model reads next. */
export function toolMessage(results: AiToolResult[]): ToolModelMessage {
  return {
    role: 'tool',
    content: results.map((result) => ({
      type: 'tool-result' as const,
      toolCallId: result.toolCallId,
      toolName: result.toolName,
      output:
        result.error !== undefined
          ? { type: 'error-text' as const, value: result.error }
          : typeof result.output === 'string'
            ? { type: 'text' as const, value: result.output }
            : { type: 'json' as const, value: (result.output ?? null) as never },
    })),
  };
}
