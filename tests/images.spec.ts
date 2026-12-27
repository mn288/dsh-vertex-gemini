import { describe, expect, it, vi } from 'vitest'
import type { ContentBlock, ImageBlock, Message } from '@deepseek-ai/dsh-llm'
import { createAssistantMessage, createToolResultMessage, createUserMessage, ToolCallId } from '@deepseek-ai/dsh-llm'
import { IMAGE_MAX_LONG_EDGE, prepareImages, requestTarget } from '../src/images.ts'
import type { ImageRequestStore } from '../src/images.ts'
import { catalogModelInfo } from '../src/model-info.ts'
import { serializeMessages, TOOL_IMAGE_NOTE } from '../src/serialize.ts'
import { Config, resolveAdapterOptions } from '../src/index.ts'

const VISION = 'gemini-vision'
const TEXT = 'gemini-text'
const connection = resolveAdapterOptions({
  project: 'p',
  models: [
    { id: VISION, inputModalities: ['text', 'image'] },
    { id: TEXT },
  ],
  maxImagesPerRequest: 2,
})

function attachment(id: string, width = 10, height = 10): ImageBlock['attachment'] {
  return { attachmentId: `sha256:${id.repeat(64)}`, mediaType: 'image/png', bytes: 3, width, height } as unknown as ImageBlock['attachment']
}

function userImage(ref: ImageBlock['attachment'], text = 'look'): ReturnType<typeof createUserMessage> {
  return createUserMessage({ content: [{ type: 'text', text }, { type: 'image', attachment: ref }], source: { kind: 'user' } })
}

/** A dsh 0.2 tool-role message; the 0.1 library under test has no constructor for it. */
function toolMessage(callId: string, content: ContentBlock[]): Message {
  return { id: `m-${callId}`, role: 'tool', toolCallId: ToolCallId(callId), content, source: { kind: 'tool' } } as unknown as Message
}

function store():ImageRequestStore & { readImageRequest: ReturnType<typeof vi.fn> } {
  return {
    readImageRequest: vi.fn((ref: ImageBlock['attachment']) => Promise.resolve({
      data: new Uint8Array([1, 2, 3]),
      mediaType: 'image/png',
      width: ref.width,
      height: ref.height,
    })),
  }
}

describe('image capability configuration', () => {
  it('keeps models text-only unless the catalog entry opts into image', () => {
    expect(connection.models.find(model => model.id === TEXT)?.inputModalities).toBeUndefined()
    expect(catalogModelInfo('vertex-ai', { id: TEXT }).inputModalities).toEqual(['text'])
    expect(catalogModelInfo('vertex-ai', { id: VISION, inputModalities: ['text', 'image'] }).inputModalities)
      .toEqual(['text', 'image'])
  })

  it('normalizes an omitted modality list to text through the schema', () => {
    expect(Config({ models: [{ id: TEXT }] }).models?.[0]?.inputModalities).toEqual(['text'])
  })

  it('rejects modality lists without text, with duplicates, and non-positive image bounds', () => {
    expect(() => resolveAdapterOptions({ models: [{ id: 'x', inputModalities: ['image'] }] })).toThrow(/must include text/)
    expect(() => resolveAdapterOptions({ models: [{ id: 'x', inputModalities: ['text', 'text'] }] })).toThrow(/duplicates/)
    expect(() => resolveAdapterOptions({ maxImagesPerRequest: 0 })).toThrow(/maxImagesPerRequest/)
    expect(() => resolveAdapterOptions({ imageMaxBytes: 1.5 })).toThrow(/imageMaxBytes/)
  })
})

describe('requestTarget', () => {
  it('caps the long edge without enlarging small images', () => {
    expect(requestTarget(attachment('a', 6144, 3072), 100)).toEqual({ width: IMAGE_MAX_LONG_EDGE, height: 1536, maxBytes: 100, maxImageBytes: 100, imageTargetBytes: 100 })
    expect(requestTarget(attachment('a', 640, 480), 100)).toEqual({ width: 640, height: 480, maxBytes: 100, maxImageBytes: 100, imageTargetBytes: 100 })
  })
})

describe('prepareImages', () => {
  it('identifies attachment failures before the transport starts', async () => {
    const attachments = store()
    attachments.readImageRequest.mockRejectedValueOnce(new Error('Invalid image dimensions'))
    await expect(prepareImages([userImage(attachment('a'))], connection, VISION, attachments))
      .rejects.toMatchObject({ code: 'INVALID_REQUEST', message: 'Could not prepare image for Vertex: Invalid image dimensions' })
  })

  it('passes text-only history through without touching the store', async () => {
    const messages = [createUserMessage({ content: [{ type: 'text', text: 'hi' }], source: { kind: 'user' } })]
    const attachments = store()
    const prepared = await prepareImages(messages, connection, TEXT, attachments)
    expect(prepared.messages).toBe(messages)
    expect(prepared.images).toBeUndefined()
    expect(attachments.readImageRequest).not.toHaveBeenCalled()
  })

  it('refuses images for a model that did not opt in, or without the attachment service', async () => {
    await expect(prepareImages([userImage(attachment('a'))], connection, TEXT, store()))
      .rejects.toMatchObject({ code: 'UNSUPPORTED_CONTENT' })
    await expect(prepareImages([userImage(attachment('a'))], connection, VISION, undefined))
      .rejects.toMatchObject({ code: 'UNSUPPORTED_CONTENT' })
  })

  it('reads each distinct image once at the bounded target', async () => {
    const ref = attachment('a', 4000, 1000)
    const attachments = store()
    const prepared = await prepareImages([userImage(ref), userImage(ref)], connection, VISION, attachments)
    expect(attachments.readImageRequest).toHaveBeenCalledTimes(1)
    expect(attachments.readImageRequest).toHaveBeenCalledWith(ref, {
      width: 3072, height: 768, maxBytes: connection.imageMaxBytes,
      maxImageBytes: connection.imageMaxBytes, imageTargetBytes: connection.imageMaxBytes,
    }, undefined)
    expect(prepared.images?.size).toBe(1)
  })

  it('replaces the oldest occurrences with text once the request exceeds its image count', async () => {
    const history = [userImage(attachment('a')), userImage(attachment('b')), userImage(attachment('c'))]
    const prepared = await prepareImages(history, connection, VISION, store())
    expect(prepared.messages[0]?.content.some(block => block.type === 'image')).toBe(false)
    expect(prepared.messages[0]?.content[1]).toMatchObject({ type: 'text' })
    expect(prepared.messages.slice(1).every(message => message.content.some(block => block.type === 'image'))).toBe(true)
    expect([...prepared.images?.keys() ?? []]).toEqual([attachment('b').attachmentId, attachment('c').attachmentId])
    expect(history[0]?.content.some(block => block.type === 'image')).toBe(true)
  })
})

describe('serializeMessages with images', () => {
  it('sends a user image as ordered text, handle, and inline data URL parts', async () => {
    const ref = attachment('a')
    const { messages, images } = await prepareImages([userImage(ref, 'what is this?')], connection, VISION, store())
    const wire = serializeMessages(messages, VISION, undefined, images)
    expect(wire).toHaveLength(1)
    expect(wire[0]).toMatchObject({
      role: 'user',
      content: [
        { type: 'text', text: 'what is this?' },
        { type: 'text' },
        { type: 'image_url', image_url: { url: 'data:image/png;base64,AQID' } },
      ],
    })
  })

  it('keeps text-only user content a string when images are enabled', () => {
    const wire = serializeMessages([createUserMessage({ content: [{ type: 'text', text: 'hi' }], source: { kind: 'user' } })], VISION, undefined, new Map())
    expect(wire).toEqual([{ role: 'user', content: 'hi' }])
  })

  it('moves tool-result images into one user message after the tool messages', async () => {
    const ref = attachment('a')
    const history = [
      createAssistantMessage({ content: [{ type: 'tool-call', id: ToolCallId('c1'), name: 'read', arguments: '{}' }], source: { provider: 'vertex-ai', model: VISION } }),
      createToolResultMessage({ callId: ToolCallId('c1'), content: [{ type: 'text', text: 'diagram.png' }, { type: 'image', attachment: ref }], isError: false }),
    ]
    const { messages, images } = await prepareImages(history, connection, VISION, store())
    const wire = serializeMessages(messages, VISION, undefined, images)
    expect(wire.slice(1)).toMatchObject([
      { role: 'tool', tool_call_id: 'c1', content: `diagram.png\n${TOOL_IMAGE_NOTE}` },
      { role: 'user', content: [{ type: 'text' }, { type: 'image_url', image_url: { url: 'data:image/png;base64,AQID' } }] },
    ])
  })

  it('serializes a dsh 0.2 tool-role message as a tool message, not a user message', () => {
    const tool = toolMessage('c1', [{ type: 'text', text: 'out' }])
    expect(serializeMessages([tool], VISION)).toEqual([{ role: 'tool', tool_call_id: 'c1', content: 'out' }])
  })

  it('keeps parallel dsh 0.2 tool results together before their images', async () => {
    const history = [
      createAssistantMessage({
        content: [
          { type: 'tool-call', id: ToolCallId('c1'), name: 'read', arguments: '{}' },
          { type: 'tool-call', id: ToolCallId('c2'), name: 'read', arguments: '{}' },
        ],
        source: { provider: 'vertex-ai', model: VISION },
      }),
      toolMessage('c1', [{ type: 'image', attachment: attachment('a') }]),
      toolMessage('c2', [{ type: 'image', attachment: attachment('b') }]),
    ]
    const { messages, images } = await prepareImages(history, connection, VISION, store())
    const wire = serializeMessages(messages, VISION, undefined, images)
    expect(wire.map(message => message.role)).toEqual(['assistant', 'tool', 'tool', 'user'])
    expect(wire[1]).toMatchObject({ tool_call_id: 'c1', content: TOOL_IMAGE_NOTE })
    expect((wire[3]?.content as unknown[]).filter(part => (part as { type: string }).type === 'image_url')).toHaveLength(2)
  })

  it('still refuses an image outside user content', () => {
    const assistant = createAssistantMessage({ content: [{ type: 'image', attachment: attachment('a') }], source: { provider: 'vertex-ai', model: VISION } })
    expect(() => serializeMessages([assistant], VISION, undefined, new Map()))
      .toThrow(expect.objectContaining({ code: 'UNSUPPORTED_CONTENT' }))
  })
})
