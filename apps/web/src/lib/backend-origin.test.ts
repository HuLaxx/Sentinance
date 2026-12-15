import { describe, expect, it } from "vitest";
import { backendOrigin } from "./backend-origin";

describe("backendOrigin", () => {
  it("accepts HTTPS and local HTTP", () => {
    expect(backendOrigin("https://api.example.org/base")?.origin).toBe("https://api.example.org");
    expect(backendOrigin("http://localhost:8000")?.origin).toBe("http://localhost:8000");
    expect(backendOrigin("http://127.0.0.1:8000")?.origin).toBe("http://127.0.0.1:8000");
  });

  it("refuses plain HTTP, credentials and malformed URLs", () => {
    expect(backendOrigin("http://api.example.org")).toBeNull();
    expect(backendOrigin("http://api:8000")).toBeNull();
    expect(backendOrigin("https://user:pass@api.example.org")).toBeNull();
    expect(backendOrigin("ftp://localhost")).toBeNull();
    expect(backendOrigin("not a url")).toBeNull();
  });

  it("allows plain HTTP to exactly one named in-cluster host", () => {
    expect(backendOrigin("http://api:8000", "api")?.origin).toBe("http://api:8000");
    expect(backendOrigin("http://api.evil.example", "api")).toBeNull();
    expect(backendOrigin("http://other:8000", "api")).toBeNull();
    expect(backendOrigin("http://user:pass@api:8000", "api")).toBeNull();
  });

  it("never lets the in-cluster setting open a public host name", () => {
    expect(backendOrigin("http://api.example.org", "api.example.org")).toBeNull();
    expect(backendOrigin("http://203.0.113.7", "203.0.113.7")).toBeNull();
    expect(backendOrigin("http://api:8000", "")).toBeNull();
    expect(
      backendOrigin("http://api.sentinance.svc.cluster.local", "api.sentinance.svc.cluster.local")?.hostname,
    ).toBe("api.sentinance.svc.cluster.local");
  });
});
