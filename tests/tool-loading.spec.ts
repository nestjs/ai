/**
 * Tools loaded on demand: the provider options of an agent function's tool definition (Anthropic's `deferLoading`).
 * Fake models.
 */
import { Injectable } from '@nestjs/common';
import type { TestingModule } from '@nestjs/testing';
import * as z from 'zod';
import { AgentFunction, AiTools } from '../lib/index.js';
import { FakeModel } from '../lib/testing/index.js';
import { createAi } from './support/module.js';

@Injectable()
class OrderTools {
  readonly found: string[] = [];

  @AgentFunction({
    name: 'find-order',
    description: 'Find an order by its id',
    inputSchema: z.object({ orderId: z.string() }),
    providerOptions: { anthropic: { deferLoading: true } },
  })
  find({ orderId }: { orderId: string }) {
    this.found.push(orderId);
    return { orderId, status: 'shipped' };
  }

  @AgentFunction({ name: 'list-orders', description: 'List the latest orders' })
  list() {
    return [];
  }
}

describe('tools loaded on demand', () => {
  let moduleRef: TestingModule | undefined;

  afterEach(async () => {
    await moduleRef?.close();
    moduleRef = undefined;
  });

  describe("an agent function's providerOptions", () => {
    it('reach the provider with its tool definition, and only its own', async () => {
      const model = new FakeModel(['Hello']);
      const { moduleRef: ref, ai } = await createAi({ models: { default: model } }, { providers: [OrderTools] });
      moduleRef = ref;

      await ai.generateText({ prompt: 'Where is my order?', tools: [OrderTools] });

      expect(model.lastCall!.options.tools).toEqual([
        expect.objectContaining({ type: 'function', name: 'find-order', providerOptions: { anthropic: { deferLoading: true } } }),
        expect.not.objectContaining({ providerOptions: expect.anything() }),
      ]);
    });

    it('are part of the `ai` tools of select(), for code that calls `ai` itself', async () => {
      const { moduleRef: ref } = await createAi({ models: { default: new FakeModel() } }, { providers: [OrderTools] });
      moduleRef = ref;

      const tools = moduleRef.get(AiTools).select([OrderTools]);

      expect(tools['find-order']).toMatchObject({ providerOptions: { anthropic: { deferLoading: true } } });
      expect(tools['list-orders']).not.toHaveProperty('providerOptions');
    });
  });
});
