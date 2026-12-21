/** Read the publisher catalogs for picker discovery; inference access remains project-specific. */
import type { VertexCatalogModel, VertexConnectionOptions } from './config.ts'

/** Validate one publisher catalog page before combining it with earlier pages. */
function catalogPage(body: unknown, publisher: string): { models: VertexCatalogModel[]; nextPageToken: string } {
  if (typeof body !== 'object' || body === null) throw new Error('Invalid Vertex model catalog')
  const page = body as { publisherModels?: unknown; nextPageToken?: unknown }
  if (page.publisherModels !== undefined && !Array.isArray(page.publisherModels)) throw new Error('Invalid Vertex model catalog entries')
  if (page.nextPageToken !== undefined && typeof page.nextPageToken !== 'string') throw new Error('Invalid Vertex catalog page token')
  const models: VertexCatalogModel[] = []
  const prefix = `publishers/${publisher}/models/`
  for (const entry of page.publisherModels ?? []) {
    if (typeof entry !== 'object' || entry === null || typeof entry.name !== 'string') throw new Error('Invalid Vertex model catalog entry')
    if (!entry.name.startsWith(prefix)) continue
    const id = entry.name.slice(prefix.length)
    // These specialized endpoints do not implement this adapter's text/tool chat protocol.
    if (/image|banana|tts|audio|transcribe|live|embedding|robotics/i.test(id)) continue
    // Gemini is served natively; partner publishers only answer the OpenAI-compatible route as managed `-maas` models.
    if (!(/^gemini-[\w.-]+$/.test(id) && publisher === 'google') && !/^[\w.-]+-maas$/.test(id)) continue
    // Partner ids carry their publisher so the wire id (`publisher/model`) is unambiguous.
    models.push({
      id: publisher === 'google' && id.startsWith('gemini-') ? id : `${publisher}/${id}`,
      name: typeof entry.displayName === 'string' ? entry.displayName : id,
    })
  }
  return { models, nextPageToken: page.nextPageToken ?? '' }
}

/**
 * Quota projects to bill a catalog read to, in preference order. `accepted`
 * is the index of the first one the catalog answered, shared across publishers
 * so a denied candidate is not retried on every page.
 */
interface QuotaProjects {
  candidates: readonly (string | undefined)[]
  accepted: number
}

/** List one publisher's catalog, following every page. */
async function discoverPublisher(
  quota: QuotaProjects,
  bearer: string,
  publisher: string,
  signal: AbortSignal,
): Promise<VertexCatalogModel[]> {
  const models: VertexCatalogModel[] = []
  const tokens = new Set<string>()
  let pageToken = ''
  do {
    const url = new URL(`https://aiplatform.googleapis.com/v1beta1/publishers/${encodeURIComponent(publisher)}/models`)
    url.searchParams.set('pageSize', '300')
    if (pageToken) url.searchParams.set('pageToken', pageToken)
    const request = (quotaProject: string | undefined): Promise<Response> => fetch(url, {
      headers: {
        authorization: `Bearer ${bearer}`,
        ...quotaProject === undefined ? {} : { 'x-goog-user-project': quotaProject },
      },
      signal,
    })
    let response = await request(quota.candidates[quota.accepted])
    // The quota-project header needs serviceusage.services.use on that project, and a
    // user login is refused without any quota project, so each candidate gets its turn.
    while (response.status === 403 && quota.accepted < quota.candidates.length - 1) {
      quota.accepted += 1
      response = await request(quota.candidates[quota.accepted])
    }
    if (!response.ok) throw new Error(`Vertex model discovery failed (HTTP ${response.status})`)
    const page = catalogPage(await response.json(), publisher)
    models.push(...page.models)
    pageToken = page.nextPageToken
    if (pageToken && tokens.has(pageToken)) throw new Error('Repeated Vertex catalog page token')
    tokens.add(pageToken)
  } while (pageToken)
  return models
}

/**
 * List chat models from the configured publisher and every discovery publisher,
 * following every catalog page. The primary publisher must answer; a partner
 * publisher the credential cannot read (not enabled, no access) is skipped so
 * it never hides the models that are reachable.
 * @param connection - connection snapshot for this picker operation.
 * @param bearer - Google OAuth access token.
 * @param credentialQuotaProject - quota project of the login itself, tried
 *   when the configured project refuses to be billed for the catalog read.
 * @returns unique advisory model entries; this does not verify inference permissions.
 */
export async function discoverModels(
  connection: VertexConnectionOptions,
  bearer: string,
  credentialQuotaProject?: string,
): Promise<VertexCatalogModel[]> {
  const models = new Map<string, VertexCatalogModel>()
  const quota: QuotaProjects = { candidates: [...new Set([connection.project, credentialQuotaProject, undefined])], accepted: 0 }
  const signal = AbortSignal.timeout(connection.discoveryTimeoutMs)
  const add = (found: VertexCatalogModel[]): void => {
    for (const model of found) {
      if (!models.has(model.id)) models.set(model.id, model)
    }
  }
  add(await discoverPublisher(quota, bearer, connection.publisher, signal))
  const partners = connection.discoveryPublishers.filter(publisher => publisher !== connection.publisher)
  const settled = await Promise.allSettled(partners.map(publisher => discoverPublisher({ ...quota }, bearer, publisher, signal)))
  for (const result of settled) {
    if (result.status === 'fulfilled') add(result.value)
  }
  return [...models.values()]
}
