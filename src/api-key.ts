/**
 * Validate a resolved access token before it reaches the `Authorization`
 * header. dsh-llm exported this check through 0.2.1 and dropped it in 0.2.2;
 * the plugin keeps its own copy so one build runs on every supported runtime.
 *
 * @module dsh-llm-vertex/api-key
 */
import { INVALID_CREDENTIAL_CODE, LlmError } from '@deepseek-ai/dsh-llm'

/** Printable ASCII without spaces: every byte an HTTP header value can carry. */
const LEGAL_API_KEY = /^[\x21-\x7E]+$/

/**
 * Trim a resolved key and reject one no request could send. The message names
 * the credential reference and never the value.
 * @param raw - the value the credential store or launch environment returned.
 * @param pkg - the package named in the error message.
 * @param ref - the credential reference the value resolved from.
 * @returns the trimmed key.
 * @throws LlmError with `INVALID_CREDENTIAL_CODE` when the key is blank or holds a character outside printable ASCII.
 */
export function assertUsableApiKey(raw: string, pkg: string, ref: string): string {
  const value = raw.trim()
  if (value.length === 0) {
    throw new LlmError(
      `${pkg}: the API key resolved from ${ref} is blank; set ${ref} to the raw key (the web Models page writes it)`
      + ' or export it in the launching environment',
      INVALID_CREDENTIAL_CODE,
    )
  }
  if (!LEGAL_API_KEY.test(value)) {
    throw new LlmError(
      `${pkg}: the API key resolved from ${ref} contains characters no HTTP header can carry;`
      + ` set ${ref} to the raw key alone (the web Models page writes it)`,
      INVALID_CREDENTIAL_CODE,
    )
  }
  return value
}
