/**
 * Request-image preparation for image-capable catalog models: read each
 * retained image through the host attachment service at a bounded size, and
 * replace the oldest occurrences with text once a request carries more than
 * the configured count. History is never mutated.
 *
 * @module dsh-llm-vertex/images
 */

import { contentHasImage, LlmError, offloadedImageText } from '@deepseek-ai/dsh-llm'
import type { ContentBlock, ImageBlock, Message } from '@deepseek-ai/dsh-llm'
import type { VertexConnectionOptions } from './config.ts'

/** Durable image reference carried by an image block. */
export type ImageRef = ImageBlock['attachment']

/** Longest image edge sent to Gemini; larger sources are scaled down, smaller ones are never enlarged. */
export const IMAGE_MAX_LONG_EDGE = 3072

/** Older hosts use maxBytes. dsh 0.3 requires both a hard limit and an encoding target. */
interface ImageRequestTarget {
  width: number
  height: number
  maxBytes: number
  maxImageBytes: number
  imageTargetBytes: number
}

/** Request-sized bytes of one image, as returned by the host attachment service. */
export interface PreparedImage {
  data: Uint8Array
  mediaType: string
  width: number
  height: number
}

/**
 * The slice of the host `attachments` service this adapter uses. Declared
 * structurally so the plugin does not depend on the attachment package.
 */
export interface ImageRequestStore {
  readImageRequest(
    ref: ImageRef,
    target: ImageRequestTarget,
    signal?: AbortSignal,
  ): Promise<PreparedImage>
}

/** History projected for one request, with the bytes of every image it still carries. */
export interface PreparedImages {
  messages: readonly Message[]
  /** Keyed by attachment id; absent when the request carries no image. */
  images?: ReadonlyMap<string, PreparedImage>
}

/** Aspect-preserving dimensions with the long edge capped at {@link IMAGE_MAX_LONG_EDGE}. */
export function requestTarget(ref: ImageRef, maxBytes: number): ImageRequestTarget {
  const scale = Math.min(1, IMAGE_MAX_LONG_EDGE / Math.max(ref.width, ref.height))
  return {
    width: Math.max(1, Math.round(ref.width * scale)),
    height: Math.max(1, Math.round(ref.height * scale)),
    maxBytes,
    maxImageBytes: maxBytes,
    imageTargetBytes: maxBytes,
  }
}

/**
 * Whether a message may carry images: user content, and tool results — which
 * dsh 0.1 files under `user` and dsh 0.2 under its own `tool` role.
 */
export function mayCarryImages(message: Message): boolean {
  const role: string = message.role
  return role === 'user' || role === 'tool'
}

/** Image references of user content and tool-result content, in request order. */
function* imageRefs(blocks: readonly ContentBlock[]): Generator<ImageRef> {
  for (const block of blocks) {
    if (block.type === 'image') yield block.attachment
    else if (block.type === 'tool-result') yield* imageRefs(block.content)
  }
}

/** Replace the first `count` image occurrences with their offload placeholder text. */
function offloadOldest(messages: readonly Message[], count: number): readonly Message[] {
  let remaining = count
  const project = (blocks: readonly ContentBlock[]): ContentBlock[] => blocks.map((block) => {
    if (remaining > 0 && block.type === 'image') {
      remaining -= 1
      return { type: 'text', text: offloadedImageText(block.attachment) }
    }
    if (remaining > 0 && block.type === 'tool-result' && contentHasImage(block.content)) {
      return { ...block, content: project(block.content) }
    }
    return block
  })
  return messages.map(message =>
    remaining > 0 && contentHasImage(message.content) ? { ...message, content: project(message.content) } : message)
}

/**
 * Prepare the images of one request. A request without images passes through
 * untouched, so text-only traffic is byte-identical to the text-only adapter.
 * @param messages - complete request history; never mutated.
 * @param connection - connection facts of the same generation as the request.
 * @param model - harness model id of the request.
 * @param store - host attachment service, when mounted.
 * @param signal - request cancellation.
 * @returns projected history and the bytes of every image it still carries.
 */
export async function prepareImages(
  messages: readonly Message[],
  connection: VertexConnectionOptions,
  model: string,
  store: ImageRequestStore | undefined,
  signal?: AbortSignal,
): Promise<PreparedImages> {
  if (!messages.some(message => contentHasImage(message.content))) return { messages }
  const entry = connection.models.find(candidate => candidate.id === model)
  if (entry?.inputModalities?.includes('image') !== true) {
    throw new LlmError(
      `The Vertex model "${model}" is not configured for image input; add inputModalities: [text, image] to its catalog entry.`,
      'UNSUPPORTED_CONTENT',
    )
  }
  if (store === undefined) {
    throw new LlmError('Vertex image input requires the attachment service.', 'UNSUPPORTED_CONTENT')
  }
  if (messages.some(message => !mayCarryImages(message) && contentHasImage(message.content))) {
    throw new LlmError('Vertex accepts images only in user messages and tool results.', 'UNSUPPORTED_CONTENT')
  }
  const total = messages.reduce((sum, message) => sum + [...imageRefs(message.content)].length, 0)
  const projected = total > connection.maxImagesPerRequest
    ? offloadOldest(messages, total - connection.maxImagesPerRequest)
    : messages
  const images = new Map<string, PreparedImage>()
  for (const message of projected) {
    for (const ref of imageRefs(message.content)) {
      if (images.has(ref.attachmentId)) continue
      try {
        images.set(ref.attachmentId, await store.readImageRequest(ref, requestTarget(ref, connection.imageMaxBytes), signal))
      } catch (cause) {
        if (signal?.aborted || cause instanceof LlmError) throw cause
        const detail = cause instanceof Error ? `: ${cause.message}` : ''
        throw new LlmError(`Could not prepare image for Vertex${detail}`, 'INVALID_REQUEST', { cause })
      }
    }
  }
  return { messages: projected, images }
}
