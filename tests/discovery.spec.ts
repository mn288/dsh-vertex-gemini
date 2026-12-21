import { afterEach, describe, expect, it, vi } from 'vitest'
import { VertexAdapter, resolveAdapterOptions } from '../src/index.ts'

afterEach(() => { vi.unstubAllGlobals() })

function adapter(config: Parameters<typeof resolveAdapterOptions>[0] = {}) {
  const onDiscoveryError = vi.fn()
  const resolveBearer = vi.fn(async () => 'test-bearer')
  const connection = resolveAdapterOptions({ project: 'test-project', ...config })
  const onModelsChanged = vi.fn()
  const instance = new VertexAdapter({
    options: () => connection,
    resolveBearer,
    onDiscoveryError,
    onModelsChanged,
  })
  return { instance, resolveBearer, onDiscoveryError, onModelsChanged }
}

describe('picker model discovery', () => {
  it('respects the catalog page limit and discovers current Gemini 4 models', async () => {
    const fetcher = vi.fn(async (input: URL | string | Request) => {
      const url = new URL(String(input))
      if (Number(url.searchParams.get('pageSize')) > 300) {
        return Response.json({ error: { message: 'Maximum page size is 300' } }, { status: 400 })
      }
      return Response.json(url.searchParams.has('pageToken')
        ? { publisherModels: [{ name: 'publishers/google/models/gemini-4-carbon', displayName: 'Gemini 4 Carbon' }] }
        : { publisherModels: [{ name: 'publishers/google/models/gemini-4-hydrogen', displayName: 'Gemini 4 Hydrogen' }], nextPageToken: 'next' })
    })
    vi.stubGlobal('fetch', fetcher)
    const { instance, onModelsChanged, onDiscoveryError } = adapter({ discoveryPublishers: [] })
    await instance.listModels('vertex-ai')
    await vi.waitFor(() => { expect(onModelsChanged).toHaveBeenCalledOnce() })
    expect((await instance.listModels('vertex-ai')).map(model => model.id)).toEqual([
      'gemini-3.8-flash', 'gemini-4-hydrogen', 'gemini-4-carbon',
    ])
    expect(fetcher).toHaveBeenCalledTimes(2)
    expect(onDiscoveryError).not.toHaveBeenCalled()
  })

  it('follows catalog pages, filters specialized models, and preserves configured labels', async () => {
    const fetcher = vi.fn()
      .mockResolvedValueOnce(Response.json({ publisherModels: [
        { name: 'publishers/google/models/gemini-3.8-flash', displayName: 'Catalog Flash' },
        { name: 'publishers/google/models/gemini-test-pro', displayName: 'Gemini Test Pro' },
        { name: 'publishers/google/models/gemini-test-image' },
        { name: 'publishers/google/models/gemini-test-live' },
        { name: 'publishers/google/models/gemini-test-tts' },
        { name: 'publishers/google/models/text-embedding-005' },
        { name: 'publishers/other/models/gemini-test' },
      ], nextPageToken: 'page 2' }))
      .mockResolvedValueOnce(Response.json({ publisherModels: [
        { name: 'publishers/google/models/gemini-test-pro' },
        { name: 'publishers/google/models/gemini-test-flash' },
      ] }))
    vi.stubGlobal('fetch', fetcher)
    const { instance, resolveBearer, onModelsChanged } = adapter()
    await expect(instance.listModels('vertex-ai')).resolves.toHaveLength(1)
    await vi.waitFor(() => { expect(onModelsChanged).toHaveBeenCalledOnce() })
    const models = await instance.listModels('vertex-ai')
    expect(models.map(model => [model.id, model.name])).toEqual([
      ['gemini-3.8-flash', 'Gemini 3.8 Flash'],
      ['gemini-test-pro', 'Gemini Test Pro'],
      ['gemini-test-flash', 'gemini-test-flash'],
    ])
    expect(models.every(model => model.provider === 'vertex-ai')).toBe(true)
    expect(resolveBearer).toHaveBeenCalledOnce()
    expect(String(fetcher.mock.calls[0]?.[0])).toBe('https://aiplatform.googleapis.com/v1beta1/publishers/google/models?pageSize=300')
    expect(fetcher.mock.calls[0]?.[1]).toMatchObject({ headers: {
      authorization: 'Bearer test-bearer', 'x-goog-user-project': 'test-project',
    } })
    expect(String(fetcher.mock.calls[1]?.[0])).toContain('pageToken=page+2')
  })

  it('adds partner managed models and skips publishers the credential cannot read', async () => {
    const fetcher = vi.fn(async (input: URL | string | Request) => {
      const url = String(input)
      if (url.includes('/publishers/google/')) return Response.json({ publisherModels: [{ name: 'publishers/google/models/gemini-test-pro' }] })
      if (url.includes('/publishers/meta/')) return Response.json({ publisherModels: [
        { name: 'publishers/meta/models/llama-test-maas', displayName: 'Llama Test' },
        { name: 'publishers/meta/models/llama-test-raw' },
      ] })
      return new Response('', { status: 403 })
    })
    vi.stubGlobal('fetch', fetcher)
    const { instance, onModelsChanged, onDiscoveryError } = adapter()
    await instance.listModels('vertex-ai')
    await vi.waitFor(() => { expect(onModelsChanged).toHaveBeenCalledOnce() })
    const models = await instance.listModels('vertex-ai')
    expect(models.map(model => model.id)).toEqual(['gemini-3.8-flash', 'gemini-test-pro', 'meta/llama-test-maas'])
    expect(onDiscoveryError).not.toHaveBeenCalled()
  })

  it('retries the catalog without the quota-project header after a 403', async () => {
    const fetcher = vi.fn(async (_url: URL | string | Request, init?: RequestInit) => {
      const headers = init?.headers as Record<string, string>
      if (headers['x-goog-user-project'] !== undefined) return new Response('', { status: 403 })
      return Response.json({ publisherModels: [{ name: 'publishers/google/models/gemma-test-maas' }] })
    })
    vi.stubGlobal('fetch', fetcher)
    const { instance, onModelsChanged, onDiscoveryError } = adapter({ discoveryPublishers: [] })
    await instance.listModels('vertex-ai')
    await vi.waitFor(() => { expect(onModelsChanged).toHaveBeenCalledOnce() })
    expect((await instance.listModels('vertex-ai')).map(model => model.id)).toContain('google/gemma-test-maas')
    expect(onDiscoveryError).not.toHaveBeenCalled()
  })

  it('falls back to the login quota project when the configured project refuses billing and no header is refused too', async () => {
    const fetcher = vi.fn(async (_url: URL | string | Request, init?: RequestInit) => {
      const headers = init?.headers as Record<string, string>
      if (headers['x-goog-user-project'] !== 'login-quota') return new Response('', { status: 403 })
      return Response.json({ publisherModels: [{ name: 'publishers/google/models/gemini-helium' }] })
    })
    vi.stubGlobal('fetch', fetcher)
    const connection = resolveAdapterOptions({ project: 'test-project', discoveryPublishers: ['meta'] })
    const onModelsChanged = vi.fn()
    const onDiscoveryError = vi.fn()
    const instance = new VertexAdapter({
      options: () => connection,
      resolveBearer: async () => 'bearer',
      resolveQuotaProject: async () => 'login-quota',
      onModelsChanged,
      onDiscoveryError,
    })
    await instance.listModels('vertex-ai')
    await vi.waitFor(() => { expect(onModelsChanged).toHaveBeenCalledOnce() })
    expect((await instance.listModels('vertex-ai')).map(model => model.id)).toEqual(['gemini-3.8-flash', 'gemini-helium'])
    // The denied project is tried once; the partner publisher starts from the accepted one.
    expect(fetcher).toHaveBeenCalledTimes(3)
    expect(onDiscoveryError).not.toHaveBeenCalled()
  })

  it('re-reads the catalog after the refresh interval and announces only a changed list', async () => {
    vi.useFakeTimers()
    try {
      let ids = ['gemini-4-hydrogen']
      const fetcher = vi.fn(async () => Response.json({ publisherModels: ids.map(id => ({ name: `publishers/google/models/${id}` })) }))
      vi.stubGlobal('fetch', fetcher)
      const { instance, onModelsChanged } = adapter({ discoveryPublishers: [], discoveryRefreshMs: 60_000 })
      await instance.listModels('vertex-ai')
      await vi.waitFor(() => { expect(onModelsChanged).toHaveBeenCalledTimes(1) })
      await instance.listModels('vertex-ai')
      expect(fetcher).toHaveBeenCalledTimes(1)

      vi.advanceTimersByTime(60_000)
      await instance.listModels('vertex-ai')
      await vi.waitFor(() => { expect(fetcher).toHaveBeenCalledTimes(2) })
      expect(onModelsChanged).toHaveBeenCalledTimes(1)

      ids = ['gemini-4-hydrogen', 'gemini-helium']
      vi.advanceTimersByTime(60_000)
      // The stale list is served while the refresh runs.
      expect((await instance.listModels('vertex-ai')).map(model => model.id)).toEqual(['gemini-3.8-flash', 'gemini-4-hydrogen'])
      await vi.waitFor(() => { expect(onModelsChanged).toHaveBeenCalledTimes(2) })
      expect((await instance.listModels('vertex-ai')).map(model => model.id)).toEqual(['gemini-3.8-flash', 'gemini-4-hydrogen', 'gemini-helium'])
    } finally {
      vi.useRealTimers()
    }
  })

  it('keeps the last good catalog when a refresh fails', async () => {
    vi.useFakeTimers()
    try {
      let fail = false
      vi.stubGlobal('fetch', vi.fn(async () => fail
        ? new Response('', { status: 500 })
        : Response.json({ publisherModels: [{ name: 'publishers/google/models/gemini-helium' }] })))
      const { instance, onModelsChanged, onDiscoveryError } = adapter({ discoveryPublishers: [], discoveryRefreshMs: 60_000 })
      await instance.listModels('vertex-ai')
      await vi.waitFor(() => { expect(onModelsChanged).toHaveBeenCalledOnce() })
      fail = true
      vi.advanceTimersByTime(60_000)
      await instance.listModels('vertex-ai')
      await vi.waitFor(() => { expect(onDiscoveryError).toHaveBeenCalledOnce() })
      expect((await instance.listModels('vertex-ai')).map(model => model.id)).toEqual(['gemini-3.8-flash', 'gemini-helium'])
    } finally {
      vi.useRealTimers()
    }
  })

  it.each([
    { discoverModels: false },
    { baseURL: 'https://gateway.example/openai' },
  ])('keeps discovery off for %j', async (config) => {
    const fetcher = vi.fn()
    vi.stubGlobal('fetch', fetcher)
    const { instance, resolveBearer } = adapter(config)
    await expect(instance.listModels('vertex-ai')).resolves.toHaveLength(1)
    expect(fetcher).not.toHaveBeenCalled()
    expect(resolveBearer).not.toHaveBeenCalled()
  })

  it.each([
    () => new Response('', { status: 403 }),
    () => Response.json({ publisherModels: 'invalid' }),
    () => Response.json({ publisherModels: [null] }),
    () => Response.json({ nextPageToken: 2 }),
    () => Response.json(null),
    () => new Response('not json'),
  ])('retains configured models and reports a failed or invalid response', async (response) => {
    vi.stubGlobal('fetch', vi.fn(async () => response()))
    const { instance, onDiscoveryError } = adapter()
    await expect(instance.listModels('vertex-ai')).resolves.toHaveLength(1)
    await vi.waitFor(() => { expect(onDiscoveryError).toHaveBeenCalledOnce() })
  })

  it('rejects repeated page tokens without losing configured models', async () => {
    const fetcher = vi.fn(async () => Response.json({ nextPageToken: 'repeat' }))
    vi.stubGlobal('fetch', fetcher)
    const { instance, onDiscoveryError } = adapter()
    await expect(instance.listModels('vertex-ai')).resolves.toHaveLength(1)
    await vi.waitFor(() => { expect(onDiscoveryError).toHaveBeenCalledOnce() })
    expect(fetcher).toHaveBeenCalledTimes(2)
    expect(onDiscoveryError).toHaveBeenCalledWith(expect.objectContaining({ message: 'Repeated Vertex catalog page token' }))
  })

  it('uses fresh connection settings on the next picker request', async () => {
    const fetcher = vi.fn<typeof fetch>(async () => Response.json({ publisherModels: [] }))
    vi.stubGlobal('fetch', fetcher)
    let config = resolveAdapterOptions({ project: 'first' })
    const instance = new VertexAdapter({ options: () => config, resolveBearer: async () => 'bearer' })
    await instance.listModels('vertex-ai')
    config = resolveAdapterOptions({ project: 'second', models: [{ id: 'custom' }] })
    await expect(instance.listModels('vertex-ai')).resolves.toMatchObject([{ id: 'custom' }])
    await vi.waitFor(() => {
      expect(fetcher.mock.calls[1]?.[1]).toMatchObject({ headers: { 'x-goog-user-project': 'second' } })
    })
  })

  it('does not discover without a project', async () => {
    const resolveBearer = vi.fn(async () => 'bearer')
    const instance = new VertexAdapter({ options: () => resolveAdapterOptions({}), resolveBearer })
    await expect(instance.listModels('vertex-ai')).resolves.toHaveLength(1)
    expect(resolveBearer).not.toHaveBeenCalled()
  })

  it('returns configured models even when credential discovery never settles', async () => {
    const resolveBearer = vi.fn(() => new Promise<string>(() => {}))
    const connection = resolveAdapterOptions({ project: 'p' })
    const instance = new VertexAdapter({ options: () => connection, resolveBearer })
    await expect(instance.listModels('vertex-ai')).resolves.toMatchObject([{ id: 'gemini-3.8-flash' }])
    await expect(instance.listModels('vertex-ai')).resolves.toHaveLength(1)
    expect(resolveBearer).toHaveBeenCalledOnce()
  })
})
