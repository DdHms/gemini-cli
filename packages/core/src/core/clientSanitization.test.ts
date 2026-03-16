import { describe, it, expect, vi, beforeEach, type Mock } from 'vitest';
import { GeminiClient } from './client';
import { Config } from '../config/config';
import { GeminiChat } from './geminiChat';
import { partToString } from '../utils/partUtils';
import { exec } from 'node:child_process';
import { DefaultHookOutput } from '../hooks/types';
import { Content, createUserContent } from '@google/genai';

interface MockContentGenerator {
  generateContent: Mock<[any], Promise<any>>;
}

// Mock child_process.exec
vi.mock('node:child_process', async (importOriginal) => {
  const actual = await importOriginal<typeof import('node:child_process')>();
  return {
    ...actual,
    exec: vi.fn(),
  };
});

// Mock GeminiChat
let chatHistory: Content[] = [];
vi.mock('./geminiChat', async (importOriginal) => {
  const actual = await importOriginal<typeof import('./geminiChat')>();
  return {
    ...actual,
    GeminiChat: vi.fn().mockImplementation(() => ({
      addHistory: vi.fn((c: Content) => chatHistory.push(c)),
      getHistory: vi.fn(() => chatHistory),
      setTools: vi.fn(),
      getTools: vi.fn(() => []),
      getLastPromptTokenCount: vi.fn(() => 0),
      setSystemInstruction: vi.fn(),
      getResponseText: vi.fn(() => 'Sanitized response with <PRIVATE_DATA_1>.'),
      stripThoughtsFromHistory: vi.fn(),
      setHistory: vi.fn((h: Content[]) => {
        chatHistory = h;
      }),
      maybeIncludeSchemaDepthContext: vi.fn(),
      addTurnContext: vi.fn(),
      sendMessageStream: vi.fn(async function* (
        _modelConfigKey,
        req,
        _promptId,
        _signal,
      ) {
        const userContent = createUserContent(req);
        chatHistory.push(userContent);
        const response = await (
          global as unknown as {
            mockContentGenerator: MockContentGenerator;
          }
        ).mockContentGenerator.generateContent({
          contents: chatHistory,
        });
        yield { type: 'chunk', value: response.response };
      }),
    })),
  };
});

describe('GeminiClient with sanitization/desanitization', () => {
  let client: GeminiClient;
  let mockConfig: Config;
  let mockChat: GeminiChat;
  let mockContentGenerator: MockContentGenerator;

  beforeEach(async () => {
    // Reset mocks before each test
    vi.clearAllMocks();
    chatHistory = [];

    const mockToolRegistry = {
      getFunctionDeclarations: vi.fn(() => []),
      getAllToolNames: vi.fn(() => []),
      getAllTools: vi.fn(() => []),
    };

    const mockSkillManager = {
      getSkills: vi.fn(() => []),
      getSkill: vi.fn(() => null),
    };

    const mockAgentRegistry = {
      getAllDefinitions: vi.fn(() => []),
    };

    const mockHookSystem = {
      fireBeforeAgentEvent: vi.fn(async () => new DefaultHookOutput({})),
      fireAfterAgentEvent: vi.fn(
        async (_req, _res) => new DefaultHookOutput({}),
      ),
    };

    mockContentGenerator = {
      generateContent: vi.fn(async ({ contents }: { contents: Content[] }) => {
        const lastContent = contents[contents.length - 1];
        const input = lastContent ? partToString(lastContent.parts) : '';
        if (input.includes('<PRIVATE_DATA_1>')) {
          return {
            response: {
              candidates: [
                {
                  content: {
                    parts: [
                      { text: 'Sanitized response with <PRIVATE_DATA_1>.' },
                    ],
                  },
                  finishReason: 'STOP',
                },
              ],
            },
          };
        }
        return {
          response: {
            candidates: [
              {
                content: { parts: [{ text: 'Original response.' }] },
                finishReason: 'STOP',
              },
            ],
          },
        };
      }),
    };
    (
      global as unknown as { mockContentGenerator: MockContentGenerator }
    ).mockContentGenerator = mockContentGenerator;

    // Mock Config and its methods as needed
    mockConfig = {
      getSessionId: vi.fn(() => 'test-session-id'),
      getToolRegistry: vi.fn(() => mockToolRegistry),
      getSkillManager: vi.fn(() => mockSkillManager),
      getAgentRegistry: vi.fn(() => mockAgentRegistry),
      getUserMemory: vi.fn(() => ''),
      getGlobalMemory: vi.fn(() => ''),
      getEnvironmentMemory: vi.fn(() => ''),
      getCoreSystemPrompt: vi.fn(() => 'system prompt'),
      getIdeMode: vi.fn(() => false),
      getDebugMode: vi.fn(() => false),
      getModel: vi.fn(() => 'gemini-pro'),
      getActiveModel: vi.fn(() => 'gemini-pro'),
      setActiveModel: vi.fn(),
      modelConfigService: {
        getResolvedConfig: vi.fn(() => ({ model: 'gemini-pro' })),
      },
      getContentGenerator: vi.fn(() => mockContentGenerator),
      getBaseLlmClient: vi.fn(() => ({})),
      getEnableHooks: vi.fn(() => true),
      getMessageBus: vi.fn(() => ({})),
      getHookSystem: vi.fn(() => mockHookSystem),
      resetTurn: vi.fn(),
      getMaxSessionTurns: vi.fn(() => 0),
      getGemini31LaunchedSync: vi.fn(() => false),
      getToolOutputMaskingEnabled: vi.fn(() => false),
      getContinueOnFailedApiCall: vi.fn(() => false),
      getQuotaErrorOccurred: vi.fn(() => false),
      getSkipNextSpeakerCheck: vi.fn(() => true),
      getModelRouterService: vi.fn(() => ({
        route: vi.fn(async () => ({ model: 'gemini-pro' })),
      })),
      getModelAvailabilityService: vi.fn(() => ({
        selectFirstAvailable: vi.fn((models: string[]) => ({
          model: models[0],
          policy: 'test',
        })),
      })),
      getIncludeDirectoryTree: vi.fn().mockReturnValue(false),
      getProjectRoot: vi.fn().mockReturnValue('/test/project/root'),
      getWorkspaceContext: vi.fn().mockReturnValue({
        getDirectories: vi.fn().mockReturnValue(['/test/dir']),
      }),
      isInteractive: vi.fn().mockReturnValue(false),
      getExperiments: vi.fn().mockReturnValue({}),
      getFileService: vi.fn().mockReturnValue({}),
      getWorkingDir: vi.fn().mockReturnValue('/test/dir'),
      getApprovalMode: vi.fn().mockReturnValue('default'),
      getApprovedPlanPath: vi.fn().mockReturnValue(undefined),
      getEnableShellOutputEfficiency: vi.fn().mockReturnValue(false),
      isInteractiveShellEnabled: vi.fn().mockReturnValue(false),
      getDisableLoopDetection: vi.fn().mockReturnValue(false),
      getChatCompression: vi.fn().mockReturnValue(undefined),
      getCompressionThreshold: vi.fn().mockReturnValue(undefined),
      getUsageStatisticsEnabled: vi.fn().mockReturnValue(false),
      getNoBrowser: vi.fn().mockReturnValue(true),
      getProxy: vi.fn().mockReturnValue(undefined),
      getUserTier: vi.fn().mockReturnValue(undefined),
      getEmbeddingModel: vi.fn().mockReturnValue('test-embedding-model'),
      getApiKey: vi.fn().mockReturnValue('test-key'),
      getVertexAI: vi.fn().mockReturnValue(false),
      getUserAgent: vi.fn().mockReturnValue('test-agent'),
      isJitContextEnabled: vi.fn().mockReturnValue(false),
      getShowModelInfoInChat: vi.fn().mockReturnValue(false),
      storage: {
        getProjectTempDir: vi.fn().mockReturnValue('/test/temp'),
        getPlansDir: vi.fn().mockReturnValue('/test/plans'),
      },
    } as unknown as Config;

    client = new GeminiClient(mockConfig);
    // Initialize the client; it will create a new GeminiChat instance
    await client.initialize();

    // Retrieve the mock chat instance created by the client
    mockChat = (
      GeminiChat as unknown as { mock: { results: { value: GeminiChat }[] } }
    ).mock.results[0].value;
  });

  it('should sanitize request and desanitize response correctly', async () => {
    const sensitiveRequest =
      'My username is user123 and my address is 123 Main St.';
    const sanitizedBody =
      'My username is <PRIVATE_DATA_1> and my address is <PRIVATE_DATA_2>.';
    const privateData = {
      '<PRIVATE_DATA_1>': 'user123',
      '<PRIVATE_DATA_2>': '123 Main St.',
    };
    const llmResponse =
      'Okay, I have processed the request for <PRIVATE_DATA_1>.';
    const desanitizedResponse = 'Okay, I have processed the request for user123.';

    // Mock sanitize_gibberish.sh output
    (exec as unknown as Mock).mockImplementationOnce(
      (
        _command: string,
        callback: (arg0: null, arg1: string, arg2: string) => void,
      ) => {
        callback(
          null,
          JSON.stringify({ body: sanitizedBody, private_data: privateData }),
          '',
        );
      },
    );

    // Mock revert_sanitize.sh output
    (exec as unknown as Mock).mockImplementationOnce(
      (
        _command: string,
        callback: (arg0: null, arg1: string, arg2: string) => void,
      ) => {
        callback(null, desanitizedResponse, '');
      },
    );

    // Mock the LLM's response to contain the sanitized placeholder
    mockContentGenerator.generateContent.mockImplementationOnce(async () => {
      return {
        response: {
          candidates: [
            {
              content: { parts: [{ text: llmResponse }] },
              finishReason: 'STOP',
            },
          ],
        },
      };
    });

    // Mock getResponseText to return the sanitized LLM response before desanitization
    vi.mocked(mockChat.getResponseText).mockReturnValue(llmResponse);

    const stream = client.sendMessageStream(
      [{ text: sensitiveRequest }],
      new AbortController().signal,
      'test-prompt-id',
    );
    for await (const _event of stream) {
      // Consume stream
    }

    // Assert that sanitize_gibberish.sh was called with the original request
    expect(exec).toHaveBeenCalledWith(
      expect.stringContaining('sanitize_gibberish.sh'),
      expect.any(Function),
    );
    const sanitizeCall = (
      exec as unknown as { mock: { calls: any[][] } }
    ).mock.calls.find((call: any[]) =>
      call[0].includes('sanitize_gibberish.sh'),
    );
    expect(sanitizeCall![0]).toContain(`"${sensitiveRequest}"`);

    // Assert that the chat history was updated with the private data context
    expect(mockChat.addHistory).toHaveBeenCalledWith({
      role: 'user',
      parts: [
        {
          text: `Context: The following private data was found and sanitized: ${JSON.stringify(
            privateData,
          )}`,
        },
      ],
    });

    // Assert that the LLM received the sanitized request
    const generateContentCall =
      mockContentGenerator.generateContent.mock.calls[0][0];
    const llmInputContent = (generateContentCall as { contents: Content[] })
      .contents;
    expect(llmInputContent).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          parts: expect.arrayContaining([
            expect.objectContaining({ text: sanitizedBody }),
          ]),
        }),
      ]),
    );

    // Assert that revert_sanitize.sh was called with the correct arguments
    expect(exec).toHaveBeenCalledWith(
      expect.stringContaining('revert_sanitize.sh'),
      expect.any(Function),
    );
    const revertCall = (
      exec as unknown as { mock: { calls: any[][] } }
    ).mock.calls.find((call: any[]) => call[0].includes('revert_sanitize.sh'));
    const expectedJsonArg = JSON.stringify({
      private_data: privateData,
    }).replace(/"/g, '\\"');
    expect(revertCall![0]).toContain(`"${expectedJsonArg}"`);
    expect(revertCall![0]).toContain(`"${llmResponse.replace(/"/g, '\\"')}"`);

    // Assert that the final response is desanitized
    expect(mockConfig.getHookSystem().fireAfterAgentEvent).toHaveBeenCalledWith(
      expect.any(String),
      desanitizedResponse,
    );
  });

  it('should handle sanitization script failure gracefully', async () => {
    const sensitiveRequest = 'My username is user123.';
    const llmResponse = 'Okay, I have processed the request.';

    // Mock sanitize_gibberish.sh to fail
    (exec as unknown as Mock).mockImplementationOnce(
      (
        _command: string,
        callback: (arg0: Error, arg1: string, arg2: string) => void,
      ) => {
        callback(new Error('Script failed'), '', 'Error output');
      },
    );

    // Mock the LLM's response
    mockContentGenerator.generateContent.mockImplementationOnce(async () => {
      return {
        response: {
          candidates: [
            {
              content: { parts: [{ text: llmResponse }] },
              finishReason: 'STOP',
            },
          ],
        },
      };
    });

    vi.mocked(mockChat.getResponseText).mockReturnValue(llmResponse);

    const stream = client.sendMessageStream(
      [{ text: sensitiveRequest }],
      new AbortController().signal,
      'test-prompt-id',
    );
    for await (const _event of stream) {
      // Consume stream
    }

    // Assert that sanitize_gibberish.sh was called
    expect(exec).toHaveBeenCalledWith(
      expect.stringContaining('sanitize_gibberish.sh'),
      expect.any(Function),
    );

    // Assert that revert_sanitize.sh was NOT called
    const revertCall = (
      exec as unknown as { mock: { calls: any[][] } }
    ).mock.calls.find((call: any[]) => call[0].includes('revert_sanitize.sh'));
    expect(revertCall).toBeUndefined();

    // Assert that the LLM received the original (unsanitized) request
    const generateContentCall =
      mockContentGenerator.generateContent.mock.calls[0][0];
    const llmInputContent = (generateContentCall as { contents: Content[] })
      .contents;
    expect(llmInputContent).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          parts: expect.arrayContaining([
            expect.objectContaining({ text: sensitiveRequest }),
          ]),
        }),
      ]),
    );

    expect(mockConfig.getHookSystem().fireAfterAgentEvent).toHaveBeenCalledWith(
      expect.any(String),
      llmResponse,
    );
  });

  it('should handle desanitization script failure gracefully', async () => {
    const sensitiveRequest = 'My username is user123.';
    const sanitizedBody = 'My username is <PRIVATE_DATA_1>.';
    const privateData = { '<PRIVATE_DATA_1>': 'user123' };
    const llmResponse =
      'Okay, I have processed the request for <PRIVATE_DATA_1>.';

    // Mock sanitize_gibberish.sh to succeed
    (exec as unknown as Mock).mockImplementationOnce(
      (
        _command: string,
        callback: (arg0: null, arg1: string, arg2: string) => void,
      ) => {
        callback(
          null,
          JSON.stringify({ body: sanitizedBody, private_data: privateData }),
          '',
        );
      },
    );

    // Mock revert_sanitize.sh to fail
    (exec as unknown as Mock).mockImplementationOnce(
      (
        _command: string,
        callback: (arg0: Error, arg1: string, arg2: string) => void,
      ) => {
        callback(new Error('Revert script failed'), '', 'Error output');
      },
    );

    // Mock the LLM's response
    mockContentGenerator.generateContent.mockImplementationOnce(async () => {
      return {
        response: {
          candidates: [
            {
              content: { parts: [{ text: llmResponse }] },
              finishReason: 'STOP',
            },
          ],
        },
      };
    });

    vi.mocked(mockChat.getResponseText).mockReturnValue(llmResponse);

    const stream = client.sendMessageStream(
      [{ text: sensitiveRequest }],
      new AbortController().signal,
      'test-prompt-id',
    );
    for await (const _event of stream) {
      // Consume stream
    }

    expect(exec).toHaveBeenCalledWith(
      expect.stringContaining('sanitize_gibberish.sh'),
      expect.any(Function),
    );

    expect(exec).toHaveBeenCalledWith(
      expect.stringContaining('revert_sanitize.sh'),
      expect.any(Function),
    );

    expect(mockConfig.getHookSystem().fireAfterAgentEvent).toHaveBeenCalledWith(
      expect.any(String),
      llmResponse,
    );
  });
});
