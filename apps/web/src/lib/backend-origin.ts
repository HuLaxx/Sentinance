const LOCAL_HOSTS = ["localhost", "127.0.0.1"];

/** Cluster service names: a single label, or anything under .svc.cluster.local. */
const CLUSTER_HOST = /^[a-z]([a-z0-9-]*[a-z0-9])?(\.[a-z0-9-]+)*\.svc\.cluster\.local$|^[a-z]([a-z0-9-]*[a-z0-9])?$/;

/**
 * Decide whether the server may call a configured backend URL.
 *
 * HTTPS is required, except for a local development host or the one in-cluster
 * service named by SENTINANCE_API_INTERNAL_HOST. That setting only accepts
 * names that public DNS cannot resolve, so it cannot allow plain HTTP to an
 * internet host. URLs that carry credentials are always refused.
 */
export function backendOrigin(
  configuredUrl: string,
  internalHost: string | undefined = process.env.SENTINANCE_API_INTERNAL_HOST,
): URL | null {
  let url: URL;
  try {
    url = new URL(configuredUrl);
  } catch {
    return null;
  }
  if (url.username || url.password) return null;
  if (url.protocol === "https:") return url;
  if (url.protocol !== "http:") return null;
  const inCluster =
    !!internalHost && url.hostname === internalHost && CLUSTER_HOST.test(internalHost);
  return LOCAL_HOSTS.includes(url.hostname) || inCluster ? url : null;
}
