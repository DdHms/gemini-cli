/**
 * @license
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { SanitizingContentGenerator } from './sanitizingContentGenerator.js';
import type { ContentGenerator } from './contentGenerator.js';
import {
  type GenerateContentParameters,
  GenerateContentResponse,
} from '@google/genai';
import { LlmRole } from '../telemetry/llmRole.js';
import * as fs from 'node:fs';
import * as child_process from 'node:child_process';

vi.mock('child_process');
vi.mock('fs');

describe('SanitizingContentGenerator', () => {
  let mockWrappedGenerator: ContentGenerator;
  let generator: SanitizingContentGenerator;
  let mockExecFile: ReturnType<typeof vi.mocked<typeof child_process.execFile>>;

  beforeEach(() => {
    mockWrappedGenerator = {
      generateContent: vi.fn(),
      generateContentStream: vi.fn(),
      countTokens: vi.fn(),
      embedContent: vi.fn(),
      userTier: undefined,
      userTierName: undefined,
      paidTier: undefined,
    } as unknown as ContentGenerator;

    generator = new SanitizingContentGenerator(mockWrappedGenerator);

    mockExecFile = vi.mocked(child_process.execFile);
    vi.mocked(fs.existsSync).mockReturnValue(true);
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  const createRequest = (text: string): GenerateContentParameters => ({
    model: 'model',
    contents: [{ role: 'user', parts: [{ text }] }],
  });

  const createResponse = (text: string): GenerateContentResponse => {
    const response = new GenerateContentResponse();
    response.candidates = [{ content: { role: 'model', parts: [{ text }] } }];
    // Use defineProperty because they are read-only properties (getters) in the class
    Object.defineProperty(response, 'text', {
      value: () => text,
      writable: true,
    });
    Object.defineProperty(response, 'data', {
      value: () => ({}),
      writable: true,
    });
    Object.defineProperty(response, 'functionCalls', {
      value: () => [],
      writable: true,
    });
    Object.defineProperty(response, 'executableCode', {
      value: () => undefined,
      writable: true,
    });
    Object.defineProperty(response, 'codeExecutionResult', {
      value: () => undefined,
      writable: true,
    });
    return response;
  };

  it('should sanitize request and revert response', async () => {
    const originalText = 'my secret is secret123';
    const sanitizedText = 'my secret is <PRIVATE_DATA_1>';
    const privateData = { '<PRIVATE_DATA_1>': 'secret123' };

    // Mock script output
    mockExecFile.mockImplementation(
      (_file: string, _args: string[], cb: unknown) => {
        const output = JSON.stringify({
          body: JSON.stringify([
            { role: 'user', parts: [{ text: sanitizedText }] },
          ]),
          private_data: privateData,
        });
        (cb as (error: Error | null, stdout: string, stderr: string) => void)(
          null,
          output,
          '',
        );
      },
    );

    // Mock wrapped generator response (LLM returns placeholder)
    const llmResponse = createResponse('The secret is <PRIVATE_DATA_1>');
    vi.mocked(mockWrappedGenerator.generateContent).mockResolvedValue(
      llmResponse,
    );

    const result = await generator.generateContent(
      createRequest(originalText),
      'prompt-id',
      LlmRole.MAIN,
    );

    // Verify sanitization call
    expect(mockExecFile).toHaveBeenCalledWith(
      'bash',
      [
        expect.stringContaining('sanitize_gibberish.sh'),
        expect.stringContaining(originalText),
      ],
      expect.any(Function),
    );

    // Verify wrapped generator called with sanitized content
    expect(mockWrappedGenerator.generateContent).toHaveBeenCalledWith(
      expect.objectContaining({
        contents: expect.arrayContaining([
          expect.objectContaining({
            parts: expect.arrayContaining([
              expect.objectContaining({ text: sanitizedText }),
            ]),
          }),
        ]),
      }),
      'prompt-id',
      LlmRole.MAIN,
    );

    // Verify reversion
    expect(result.candidates?.[0]?.content?.parts?.[0]?.text).toBe(
      'The secret is secret123',
    );
  });

  it('should handle streaming response and revert chunks', async () => {
    const originalText = 'secret';
    const sanitizedText = '<PRIVATE_DATA_1>';
    const privateData = { '<PRIVATE_DATA_1>': 'secret' };

    mockExecFile.mockImplementation(
      (_file: string, _args: string[], cb: unknown) => {
        const output = JSON.stringify({
          body: JSON.stringify([
            { role: 'user', parts: [{ text: sanitizedText }] },
          ]),
          private_data: privateData,
        });
        (cb as (error: Error | null, stdout: string, stderr: string) => void)(
          null,
          output,
          '',
        );
      },
    );

    const streamChunks = [
      createResponse('The secret '),
      createResponse('is <PRIVATE_DATA_1>'),
    ];

    async function* mockStream() {
      for (const chunk of streamChunks) {
        yield chunk;
      }
    }

    vi.mocked(mockWrappedGenerator.generateContentStream).mockResolvedValue(
      mockStream() as unknown as AsyncGenerator<GenerateContentResponse>,
    );

    const stream = await generator.generateContentStream(
      createRequest(originalText),
      'prompt-id',
      LlmRole.MAIN,
    );

    const results: GenerateContentResponse[] = [];
    for await (const chunk of stream) {
      results.push(chunk);
    }

    expect(results[0].candidates?.[0]?.content?.parts?.[0]?.text).toBe(
      'The secret ',
    );
    expect(results[1].candidates?.[0]?.content?.parts?.[0]?.text).toBe(
      'is secret',
    );
  });

  it('should protect inlineData from sanitization script', async () => {
    const imageData = 'base64data';
    const request: GenerateContentParameters = {
      model: 'model',
      contents: [
        {
          role: 'user',
          parts: [{ inlineData: { mimeType: 'image/png', data: imageData } }],
        },
      ],
    };

    mockExecFile.mockImplementation(
      (_file: string, args: string[], cb: unknown) => {
        // Script receives input with placeholder
        // args is [scriptPath, input]
        const inputArg = args[1];
        expect(inputArg).toContain('<<<INLINE_DATA_0>>>');
        expect(inputArg).not.toContain(imageData);

        const output = JSON.stringify({
          body: inputArg, // Return same body (no sanitization changes)
          private_data: {},
        });
        (cb as (error: Error | null, stdout: string, stderr: string) => void)(
          null,
          output,
          '',
        );
      },
    );

    vi.mocked(mockWrappedGenerator.generateContent).mockResolvedValue(
      createResponse('ok'),
    );

    await generator.generateContent(request, 'prompt-id', LlmRole.MAIN);

    // Verify wrapped generator received original image data
    expect(mockWrappedGenerator.generateContent).toHaveBeenCalledWith(
      expect.objectContaining({
        contents: expect.arrayContaining([
          expect.objectContaining({
            parts: expect.arrayContaining([
              expect.objectContaining({
                inlineData: expect.objectContaining({ data: imageData }),
              }),
            ]),
          }),
        ]),
      }),
      'prompt-id',
      LlmRole.MAIN,
    );
  });

  it('should revert multiple secrets correctly (longest first)', async () => {
    const privateData = {
      '<DATA_1>': 'secret',
      '<DATA_10>': 'super_secret',
    };

    // Mock the script to return this map
    mockExecFile.mockImplementation(
      (_file: string, _args: string[], cb: unknown) => {
        const output = JSON.stringify({
          body: '[]',
          private_data: privateData,
        });
        (cb as (error: Error | null, stdout: string, stderr: string) => void)(
          null,
          output,
          '',
        );
      },
    );

    vi.mocked(mockWrappedGenerator.generateContent).mockResolvedValue(
      createResponse('Val: <DATA_10>, <DATA_1>'),
    );

    const result = await generator.generateContent(
      createRequest(''),
      'id',
      LlmRole.MAIN,
    );
    expect(result.candidates?.[0]?.content?.parts?.[0]?.text).toBe(
      'Val: super_secret, secret',
    );
  });

  it('should fallback if script fails', async () => {
    mockExecFile.mockImplementation(
      (_file: string, _args: string[], cb: unknown) => {
        (cb as (error: Error | null, stdout: string, stderr: string) => void)(
          new Error('Script failed'),
          '',
          '',
        );
      },
    );

    vi.mocked(mockWrappedGenerator.generateContent).mockResolvedValue(
      createResponse('ok'),
    );

    await generator.generateContent(
      createRequest('secret'),
      'id',
      LlmRole.MAIN,
    );

    // Should proceed with unsanitized
    expect(mockWrappedGenerator.generateContent).toHaveBeenCalledWith(
      expect.objectContaining({
        contents: expect.arrayContaining([
          expect.objectContaining({
            parts: expect.arrayContaining([
              expect.objectContaining({ text: 'secret' }),
            ]),
          }),
        ]),
      }),
      'id',
      LlmRole.MAIN,
    );
  });
});
