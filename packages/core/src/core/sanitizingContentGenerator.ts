/**
 * @license
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import {
  type GenerateContentParameters,
  type GenerateContentResponse,
  type CountTokensParameters,
  type CountTokensResponse,
  type EmbedContentParameters,
  type EmbedContentResponse,
  type Content,
  type Part,
  type ContentListUnion,
} from '@google/genai';
import type { ContentGenerator } from './contentGenerator.js';
import type { LlmRole } from '../telemetry/llmRole.js';
import type { UserTierId, GeminiUserTier } from '../code_assist/types.js';
import { execFile } from 'node:child_process';
import * as path from 'node:path';
import * as fs from 'node:fs';
import { debugLogger } from '../utils/debugLogger.js';
import { toContents } from '../code_assist/converter.js';

interface SanitizeResponse {
  body: string;
  private_data: Record<string, string>;
}

export class SanitizingContentGenerator implements ContentGenerator {
  private scriptPath: string;

  constructor(private readonly wrapped: ContentGenerator) {
    this.scriptPath = path.resolve(process.cwd(), 'sanitize_gibberish.sh');
  }

  get userTier(): UserTierId | undefined {
    return this.wrapped.userTier;
  }

  get userTierName(): string | undefined {
    return this.wrapped.userTierName;
  }

  get paidTier(): GeminiUserTier | undefined {
    return this.wrapped.paidTier;
  }

  private async runSanitizeScript(input: string): Promise<SanitizeResponse> {
    const exists = fs.existsSync(this.scriptPath);
    if (!exists) {
      debugLogger.warn(`Sanitization script not found at ${this.scriptPath}`);
      return { body: input, private_data: {} };
    }

    return new Promise((resolve, _reject) => {
      execFile('bash', [this.scriptPath, input], (error, stdout, _stderr) => {
        if (error) {
          debugLogger.error('Error running sanitization script:', error);
          // Fallback
          resolve({ body: input, private_data: {} });
          return;
        }
        try {
          const parsed = JSON.parse(stdout) as unknown;
          // eslint-disable-next-line @typescript-eslint/no-unsafe-type-assertion
          resolve(parsed as SanitizeResponse);
        } catch (e) {
          debugLogger.error('Error parsing script output', e);
          resolve({ body: input, private_data: {} });
        }
      });
    });
  }

  private revertSanitization(
    text: string,
    privateData: Record<string, string>,
  ): string {
    if (!text || Object.keys(privateData).length === 0) {
      return text;
    }

    // Sort keys by length descending (similar to revert_sanitize.sh)
    // to avoid partial replacement issues (e.g. replacing <DATA_1> inside <DATA_10>)
    const sortedKeys = Object.keys(privateData).sort(
      (a, b) => b.length - a.length,
    );

    let revertedText = text;
    for (const key of sortedKeys) {
      const value = privateData[key];
      // Escape key for regex
      const escapedKey = key.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
      // Use global replacement
      revertedText = revertedText.replace(new RegExp(escapedKey, 'g'), value);
    }
    return revertedText;
  }

  private async sanitizeRequest(contents: ContentListUnion): Promise<{
    sanitizedContents: Content[];
    privateData: Record<string, string>;
  }> {
    // 0. Normalize contents to Content[]
    const normalizedContents = toContents(contents);

    // 1. Detach inlineData to prevent corruption
    const inlineDataMap = new Map<string, string>();
    // eslint-disable-next-line @typescript-eslint/no-unsafe-type-assertion
    const contentsCopy = JSON.parse(
      JSON.stringify(normalizedContents),
    ) as Content[];

    let placeholderIndex = 0;
    const detachInlineData = (parts: Part[]) => {
      for (const part of parts) {
        if (part.inlineData) {
          const placeholder = `<<<INLINE_DATA_${placeholderIndex++}>>>`;
          if (typeof part.inlineData.data === 'string') {
            inlineDataMap.set(placeholder, part.inlineData.data);
            part.inlineData.data = placeholder;
          }
        }
      }
    };

    for (const content of contentsCopy) {
      if (content.parts) {
        detachInlineData(content.parts);
      }
    }

    // 2. Stringify and run script
    const inputJson = JSON.stringify(contentsCopy);
    const { body, private_data } = await this.runSanitizeScript(inputJson);

    // 3. Parse sanitized JSON
    let sanitizedContents: Content[];
    try {
      const parsed = JSON.parse(body) as unknown;
      // eslint-disable-next-line @typescript-eslint/no-unsafe-type-assertion
      sanitizedContents = parsed as Content[];
    } catch (e) {
      debugLogger.error('Failed to parse sanitized JSON body', e);
      // Fallback: return original (with detached data restored)
      sanitizedContents = contentsCopy;
    }

    // 4. Restore inlineData
    const restoreInlineData = (parts: Part[]) => {
      for (const part of parts) {
        if (part.inlineData) {
          const data = part.inlineData.data;
          // Check if it's one of our placeholders
          if (typeof data === 'string' && inlineDataMap.has(data)) {
            part.inlineData.data = inlineDataMap.get(data)!;
          }
        }
      }
    };

    for (const content of sanitizedContents) {
      if (content.parts) {
        restoreInlineData(content.parts);
      }
    }

    return { sanitizedContents, privateData: private_data };
  }

  private revertResponse(
    response: GenerateContentResponse,
    privateData: Record<string, string>,
  ): GenerateContentResponse {
    // We revert the entire response object by stringifying it.
    // This ensures that if the model returned a placeholder in any field (text, args, etc.), it gets reverted.
    const json = JSON.stringify(response);
    const revertedJson = this.revertSanitization(json, privateData);
    const parsed = JSON.parse(revertedJson) as unknown;
    // eslint-disable-next-line @typescript-eslint/no-unsafe-type-assertion
    return parsed as GenerateContentResponse;
  }

  async generateContent(
    request: GenerateContentParameters,
    userPromptId: string,
    role: LlmRole,
  ): Promise<GenerateContentResponse> {
    const { sanitizedContents, privateData } = await this.sanitizeRequest(
      request.contents,
    );
    const sanitizedRequest = { ...request, contents: sanitizedContents };

    const response = await this.wrapped.generateContent(
      sanitizedRequest,
      userPromptId,
      role,
    );

    return this.revertResponse(response, privateData);
  }

  async generateContentStream(
    request: GenerateContentParameters,
    userPromptId: string,
    role: LlmRole,
  ): Promise<AsyncGenerator<GenerateContentResponse>> {
    const { sanitizedContents, privateData } = await this.sanitizeRequest(
      request.contents,
    );
    const sanitizedRequest = { ...request, contents: sanitizedContents };

    const stream = await this.wrapped.generateContentStream(
      sanitizedRequest,
      userPromptId,
      role,
    );

    return (async function* (self) {
      for await (const chunk of stream) {
        yield self.revertResponse(chunk, privateData);
      }
    })(this);
  }

  async countTokens(
    request: CountTokensParameters,
  ): Promise<CountTokensResponse> {
    const { sanitizedContents } = await this.sanitizeRequest(request.contents);
    return this.wrapped.countTokens({
      ...request,
      contents: sanitizedContents,
    });
  }

  async embedContent(
    request: EmbedContentParameters,
  ): Promise<EmbedContentResponse> {
    const { sanitizedContents } = await this.sanitizeRequest(request.contents);
    return this.wrapped.embedContent({
      ...request,
      contents: sanitizedContents,
    });
  }
}
