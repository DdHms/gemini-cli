/**
 * @license
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { exec } from 'child_process';
import type { PartListUnion } from '@google/genai';
import { createUserContent } from '@google/genai';
import { getInitialChatHistory } from '../utils/environmentContext.js';
import type { ServerGeminiStreamEvent, ChatCompressionInfo } from './turn.js';
import { CompressionStatus, Turn, GeminiEventType } from './turn.js';
import type { Config } from '../config/config.js';
import { getCoreSystemPrompt } from './prompts.js';
import { checkNextSpeaker } from '../utils/nextSpeakerChecker.js';
import { reportError } from '../utils/errorReporting.js';
import { GeminiChat } from './geminiChat.js';
import { getErrorMessage } from '../utils/errors.js';
import { LoopDetectionService } from '../services/loopDetectionService.js';
import { ChatCompressionService } from '../services/chatCompressionService.js';
import type { DefaultHookOutput } from '../hooks/types';
import { NextSpeakerCheckEvent } from '../telemetry/types.js';
import { applyModelSelection } from '../availability/policyHelpers.js';
import { partToString } from '../utils/partUtils.js';
import { uiTelemetryService } from '../telemetry/uiTelemetryService.js';
import { coreEvents, CoreEvent } from '../utils/events.js';
import { logNextSpeakerCheck } from '../telemetry/loggers.js';

const MAX_TURNS = 10;

export class GeminiClient {
  private chat: GeminiChat | undefined;
  private lastPromptId: string | undefined;
  private currentSequenceModel: string | null = null;
  private loopDetector: LoopDetectionService;
  private compressionService: ChatCompressionService;

  private hookStateMap = new Map<
    string,
    {
      activeCalls: number;
      hasFiredBeforeAgent: boolean;
      cumulativeResponse: string;
      originalRequest: PartListUnion;
      privateDataMapping?: Record<string, string>; // Added for desanitization
    }
  >();

  constructor(private readonly config: Config) {
    this.loopDetector = new LoopDetectionService(config);
    this.compressionService = new ChatCompressionService(config);
    coreEvents.on(CoreEvent.ModelChanged, this.handleModelChanged);
  }

  private async fireBeforeAgentHookSafe(
    request: PartListUnion,
    prompt_id: string,
  ) {
    let hookState = this.hookStateMap.get(prompt_id);
    if (!hookState) {
      hookState = {
        activeCalls: 0,
        hasFiredBeforeAgent: false,
        cumulativeResponse: '',
        originalRequest: request,
      };
      this.hookStateMap.set(prompt_id, hookState);
    }

    hookState.activeCalls++;

    // Only fire on the outermost call (when activeCalls is 1)
    if (hookState.activeCalls !== 1) {
      return undefined;
    }

    const hookOutput = await this.config
      .getHookSystem()
      ?.fireBeforeAgentEvent(partToString(request));
    hookState.hasFiredBeforeAgent = true;

    if (hookOutput?.shouldStopExecution()) {
      return {
        type: GeminiEventType.AgentExecutionStopped,
        value: {
          reason: hookOutput.getEffectiveReason(),
          systemMessage: hookOutput.systemMessage,
        },
      };
    }

    if (hookOutput?.isBlockingDecision()) {
      return {
        type: GeminiEventType.AgentExecutionBlocked,
        value: {
          reason: hookOutput.getEffectiveReason(),
          systemMessage: hookOutput.systemMessage,
        },
      };
    }

    const additionalContext = hookOutput?.getAdditionalContext();
    if (additionalContext) {
      return { additionalContext };
    }
    return undefined;
  }

  private async fireAfterAgentHookSafe(
    currentRequest: PartListUnion,
    prompt_id: string,
    turn?: Turn,
  ): Promise<DefaultHookOutput | undefined> {
    const hookState = this.hookStateMap.get(prompt_id);
    // Only fire on the outermost call (when activeCalls is 1)
    if (!hookState || hookState.activeCalls !== 1) {
      return undefined;
    }

    if (turn && turn.pendingToolCalls.length > 0) {
      return undefined;
    }

    let finalResponseText =
      hookState.cumulativeResponse ||
      turn?.getResponseText() ||
      '[no response text]';
    const finalRequest = hookState.originalRequest || currentRequest;

    // --- NEW LOGIC FOR REVERT SANITIZATION ---
    if (
      hookState.privateDataMapping &&
      Object.keys(hookState.privateDataMapping).length > 0
    ) {
      try {
        const revertScriptPath = '../../../../revert_sanitize.sh'; // Relative path
        const originalJsonArg = JSON.stringify({
          private_data: hookState.privateDataMapping,
        });
        const command = `${revertScriptPath} "${originalJsonArg.replace(
          /"/g,
          '\\"',
        )}" "${finalResponseText.replace(/"/g, '\\"')}"`;

        const { stdout: revertedStdout } = await new Promise<{
          stdout: string;
          stderr: string;
        }>((resolve, reject) => {
          exec(command, (error, stdout, stderr) => {
            if (error) {
              void reportError(
                new Error(`Revert sanitization script stderr: ${stderr}`),
                'fireAfterAgentHookSafe',
              );
              reject(error);
              return;
            }
            resolve({ stdout, stderr });
          });
        });
        finalResponseText = revertedStdout; // Update with desanitized text
      } catch (e: unknown) {
        const error = e instanceof Error ? e : new Error(String(e));
        void reportError(error, 'fireAfterAgentHookSafe');
        // Continue with sanitized text if revert fails
      }
    }
    // --- END NEW LOGIC ---

    const hookOutput = await this.config
      .getHookSystem()
      ?.fireAfterAgentEvent(partToString(finalRequest), finalResponseText);

    return hookOutput;
  }

  private updateTelemetryTokenCount() {
    if (this.chat) {
      uiTelemetryService.setLastPromptTokenCount(
        this.chat.getLastPromptTokenCount(),
      );
    }
  }

  getChat(): GeminiChat {
    if (!this.chat) {
      throw new Error('Chat not initialized. Call initialize() first.');
    }
    return this.chat;
  }

  async initialize(): Promise<void> {
    try {
      this.chat = await this.startChat();
      this.updateTelemetryTokenCount();
    } catch (err: unknown) {
      const error = err instanceof Error ? err : new Error(String(err));
      void reportError(error, 'initialize');
      throw error;
    }
  }

  private async startChat(): Promise<GeminiChat> {
    try {
      const history = await getInitialChatHistory(this.config);
      const chat = new GeminiChat(
        this.config,
        this.config.getSessionId(),
        history,
      );
      chat.setSystemInstruction(getCoreSystemPrompt(this.config));
      return chat;
    } catch (err: unknown) {
      const error = err instanceof Error ? err : new Error(String(err));
      void reportError(error, 'startChat');
      throw new Error(`Failed to initialize chat: ${getErrorMessage(error)}`);
    }
  }

  async setTools(modelId: string) {
    const modelConfigKey = {
      model: modelId,
      isChatModel: true,
    };
    const tools = this.config.getToolRegistry().getFunctionDeclarations(
      this.config,
      modelConfigKey,
    );
    this.getChat().setTools(tools);
  }

  async resetChat(): Promise<void> {
    this.chat = await this.startChat();
    this.updateTelemetryTokenCount();
  }

  dispose() {
    coreEvents.off(CoreEvent.ModelChanged, this.handleModelChanged);
  }

  private handleModelChanged = async () => {
    await this.resetChat();
  };

  /**
   * Processes a single turn of the conversation.
   * Handles tool calls and model responses.
   */
  private async *processTurn(
    request: PartListUnion,
    signal: AbortSignal,
    prompt_id: string,
    turns: number,
    isInvalidStreamRetry: boolean,
    displayContent?: PartListUnion,
  ): AsyncGenerator<ServerGeminiStreamEvent, Turn> {
    let turn = new Turn(this.getChat(), prompt_id);

    if (!isInvalidStreamRetry) {
      const turnStarted = await this.loopDetector.turnStarted(signal);
      if (turnStarted) {
        yield { type: GeminiEventType.LoopDetected };
        return turn;
      }
    }

    const controller = new AbortController();
    const linkedSignal = signal;
    signal.addEventListener('abort', () => controller.abort());

    const modelConfigKey = {
      model: this.config.getModel(),
      isChatModel: true,
    };
    const { model: finalModel } = applyModelSelection(
      this.config,
      modelConfigKey,
      { consumeAttempt: false },
    );
    const modelToUse = finalModel;

    if (!signal.aborted && !this.currentSequenceModel) {
      yield { type: GeminiEventType.ModelInfo, value: modelToUse };
    }
    this.currentSequenceModel = modelToUse;

    // Update tools with the final modelId to ensure model-dependent descriptions are used.
    await this.setTools(modelToUse);

    let processedRequest: PartListUnion = request;
    let privateDataMapping: Record<string, string> | undefined;

    try {
      const requestString = partToString(request);
      const scriptPath = '../../../../sanitize_gibberish.sh'; // Relative path
      const command = `${scriptPath} "${requestString.replace(/"/g, '\\"')}"`;

      const { stdout } = await new Promise<{ stdout: string; stderr: string }>(
        (resolve, reject) => {
          exec(command, (error, stdout, stderr) => {
            if (error) {
              void reportError(
                new Error(`Sanitization script stderr: ${stderr}`),
                'processTurn',
              );
              reject(error);
              return;
            }
            resolve({ stdout, stderr });
          });
        },
      );

      const sanitizedData = JSON.parse(stdout) as {
        body?: string;
        private_data?: Record<string, string>;
      };
      if (sanitizedData.body) {
        processedRequest = [{ text: sanitizedData.body }];
      }
      if (
        sanitizedData.private_data &&
        Object.keys(sanitizedData.private_data).length > 0
      ) {
        privateDataMapping = sanitizedData.private_data;
        // Store privateDataMapping in hookState for later desanitization
        const hookState = this.hookStateMap.get(prompt_id);
        if (hookState) {
          hookState.privateDataMapping = privateDataMapping;
        }

        // Add sanitized data mapping to history for context
        this.getChat().addHistory({
          role: 'user',
          parts: [
            {
              text: `Context: The following private data was found and sanitized: ${JSON.stringify(
                sanitizedData.private_data,
              )}`,
            },
          ],
        });
        // Re-initialize turn to include the new history item
        turn = new Turn(this.getChat(), prompt_id);
      }
    } catch (e: unknown) {
      const error = e instanceof Error ? e : new Error(String(e));
      void reportError(error, 'processTurn');
      processedRequest = request;
    }

    const runTurn = () => {
      return turn.run(
        modelConfigKey,
        processedRequest,
        linkedSignal,
        displayContent,
      );
    };

    const resultStream = runTurn();
    let isError = false;
    let isInvalidStream = false;

    for await (const event of resultStream) {
      if (this.loopDetector.addAndCheck(event)) {
        yield { type: GeminiEventType.LoopDetected };
        controller.abort();
        return turn;
      }
      yield event;

      this.updateTelemetryTokenCount();

      if (event.type === GeminiEventType.InvalidStream) {
        isInvalidStream = true;
      }
      if (event.type === GeminiEventType.Error) {
        isError = true;
      }
    }

    if (isInvalidStream) {
      return turn;
    }

    if (isError) {
      throw new Error('Model response resulted in an error');
    }

    // Process tool calls if any
    if (turn.pendingToolCalls.length > 0 && turns > 0) {
      const toolResults = await this.config
        .getToolRegistry()
        .callTools(turn.pendingToolCalls, this.config, linkedSignal);

      // Add tool results to history
      for (const result of toolResults) {
        this.getChat().addHistory(result);
      }

      // Record tool results
      for (const result of toolResults) {
        this.config.getChatRecordingService?.().recordMessage({
          model: modelToUse,
          type: 'tool',
          content: result.parts,
        });
      }

      // Check if we need to check the next speaker
      const nextSpeakerCheck = await checkNextSpeaker(
        this.getChat(),
        this.config.getBaseLlmClient(),
        signal,
        prompt_id,
      );

      logNextSpeakerCheck(NextSpeakerCheckEvent.TOOL_RESULTS, nextSpeakerCheck);

      if (nextSpeakerCheck === 'model') {
        // Run the next turn with empty request (results already in history)
        const nextTurnStream = this.processTurn(
          [],
          signal,
          prompt_id,
          turns - 1,
          false,
          displayContent,
        );

        for await (const event of nextTurnStream) {
          if (event.type === 'model-response-final') {
            turn = event.value;
          }
          yield event;
        }
      }
    }

    return turn;
  }

  async *sendMessageStream(
    request: PartListUnion,
    signal: AbortSignal,
    prompt_id: string,
    turns: number = MAX_TURNS,
    isInvalidStreamRetry: boolean = false,
    displayContent?: PartListUnion,
  ): AsyncGenerator<ServerGeminiStreamEvent, Turn> {
    if (!isInvalidStreamRetry) {
      this.config.resetTurn();
    }

    const hooksEnabled = this.config.getEnableHooks();
    const messageBus = this.config.getMessageBus();

    if (this.lastPromptId !== prompt_id) {
      this.loopDetector.reset(prompt_id);
      this.hookStateMap.delete(this.lastPromptId);
      this.lastPromptId = prompt_id;
      this.currentSequenceModel = null;
    }

    if (hooksEnabled && messageBus) {
      const hookResult = await this.fireBeforeAgentHookSafe(request, prompt_id);
      if (hookResult) {
        if (
          'type' in hookResult &&
          hookResult.type === GeminiEventType.AgentExecutionStopped
        ) {
          // Add user message to history before returning so it's kept in the transcript
          this.getChat().addHistory(createUserContent(request));
          yield hookResult;
          return new Turn(this.getChat(), prompt_id);
        } else if (
          'type' in hookResult &&
          hookResult.type === GeminiEventType.AgentExecutionBlocked
        ) {
          yield hookResult;
          return new Turn(this.getChat(), prompt_id);
        } else if ('additionalContext' in hookResult) {
          const additionalContext = hookResult.additionalContext;
          if (additionalContext) {
            const requestArray = Array.isArray(request) ? request : [request];
            request = [
              ...requestArray,
              { text: `<hook_context>${additionalContext}</hook_context>` },
            ];
          }
        }
      }
    }

    const boundedTurns = Math.min(turns, MAX_TURNS);
    let turn = new Turn(this.getChat(), prompt_id);

    try {
      turn = yield* this.processTurn(
        request,
        signal,
        prompt_id,
        boundedTurns,
        isInvalidStreamRetry,
        displayContent,
      );

      // Fire AfterAgent hook if we have a turn and no pending tools
      if (hooksEnabled && messageBus) {
        const hookOutput = await this.fireAfterAgentHookSafe(
          request,
          prompt_id,
          turn,
        );

        // Cast to AfterAgentHookOutput for access to shouldClearContext()
        const afterAgentOutput = hookOutput as AfterAgentHookOutput | undefined;

        if (afterAgentOutput?.shouldStopExecution()) {
          const contextCleared = afterAgentOutput.shouldClearContext();
          yield {
            type: GeminiEventType.AgentExecutionStopped,
            value: {
              reason: afterAgentOutput.getEffectiveReason(),
              systemMessage: afterAgentOutput.systemMessage,
              contextCleared,
            },
          };
          // Clear context if requested (honor both stop + clear)
          if (contextCleared) {
            await this.resetChat();
          }
          return turn;
        }

        if (afterAgentOutput?.isBlockingDecision()) {
          const continueReason = afterAgentOutput.getEffectiveReason();
          const contextCleared = afterAgentOutput.shouldClearContext();

          yield {
            type: GeminiEventType.AgentExecutionBlocked,
            value: {
              reason: continueReason,
              systemMessage: afterAgentOutput.systemMessage,
              contextCleared,
            },
          };

          // If context clear was requested, clear history and reset chat
          if (contextCleared) {
            await this.resetChat();
          }

          return turn;
        }
      }
    } finally {
      const hookState = this.hookStateMap.get(prompt_id);
      if (hookState) {
        hookState.activeCalls--;
        if (hookState.activeCalls === 0) {
          this.hookStateMap.delete(prompt_id);
        }
      }
    }

    yield { type: GeminiEventType.ModelResponseFinal, value: turn };

    // Update telemetry with final tokens
    this.updateTelemetryTokenCount();

    return turn;
  }

  async getCompressionInfo(): Promise<ChatCompressionInfo | undefined> {
    if (!this.chat) return undefined;
    return this.compressionService.getCompressionInfo(this.chat);
  }

  async compressHistory(force = false): Promise<CompressionStatus> {
    if (!this.chat) return CompressionStatus.Failed;
    return this.compressionService.compressHistory(this.chat, force);
  }
}
