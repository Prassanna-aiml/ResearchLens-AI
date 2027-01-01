import { useMutation, useQuery } from "@tanstack/react-query";
import { type ReactNode, useEffect, useState } from "react";
import { z } from "zod";
import { queryClient } from "../../app/query";
import { Failure, Pending } from "../../components/shared/States";
import { ApiError, request } from "../../lib/api/client";
import { agent, document, multimodal, rag } from "../../lib/api/contracts";
import { useWorkspace } from "../../stores/workspace";

import {
  account,
  clearSession,
  sessionKey,
  SessionContext,
} from "./account-state";
const catalog = z.array(
  document.extend({
    arxivId: z
      .string()
      .nullish()
      .transform((id) => id ?? undefined),
  }),
);
const exchanges = z.array(
  z.object({
    id: z.string(),
    input: z.object({ query: z.string(), document_ids: z.array(z.string()) }),
    mode: z.enum(["text", "multimodal", "agent"]),
    answer: z.union([agent, multimodal, rag]),
  }),
);
let workspaceOwner: string | null = null;

async function restoreWorkspace(owner: string, signal?: AbortSignal) {
  const [papers, history] = await Promise.all([
    request("/workspace/documents", catalog, signal),
    request("/workspace/exchanges", exchanges, signal),
  ]);
  if (signal?.aborted) return;
  if (workspaceOwner !== owner) useWorkspace.getState().clearWorkspace();
  workspaceOwner = owner;
  useWorkspace.getState().loadWorkspace(papers, history);
}

async function restoreSession(signal?: AbortSignal) {
  try {
    const user = await request("/auth/session", account, signal);
    await restoreWorkspace(user.id, signal);
    return user;
  } catch (error) {
    if (error instanceof ApiError && error.status === 401) {
      workspaceOwner = null;
      useWorkspace.getState().clearWorkspace();
      return null;
    }
    throw error;
  }
}

function SignIn() {
  const [register, setRegister] = useState(false);
  const options = useQuery({
    queryKey: ["onboarding-options"],
    queryFn: ({ signal }) =>
      request(
        "/auth/options",
        z.object({ registration_open: z.boolean() }),
        signal,
      ),
    retry: false,
  });
  const theme = useWorkspace((state) => state.theme);
  useEffect(() => {
    documentTheme(theme);
  }, [theme]);
  const mutation = useMutation({
    mutationFn: async (body: { username: string; password: string }) => {
      await request(
        register ? "/auth/register" : "/auth/login",
        account,
        undefined,
        body,
      );
      return restoreSession();
    },
    onSuccess: (user) => queryClient.setQueryData(sessionKey, user),
  });
  return (
    <main className="session-page" aria-labelledby="session-heading">
      <form
        className="surface composer session-form"
        onSubmit={(event) => {
          event.preventDefault();
          const form = new FormData(event.currentTarget);
          mutation.mutate({
            username: String(form.get("username")),
            password: String(form.get("password")),
          });
        }}
      >
        <h1 id="session-heading">ResearchLens AI</h1>
        <p>
          {register
            ? "Create a research workspace"
            : "Sign in to your research workspace"}
        </p>
        <label>
          Username
          <input
            name="username"
            autoComplete="username"
            required
            minLength={3}
            maxLength={64}
          />
        </label>
        <label>
          Password
          <input
            type="password"
            name="password"
            autoComplete={register ? "new-password" : "current-password"}
            required
            minLength={12}
            maxLength={128}
          />
        </label>
        {mutation.error && <Failure error={mutation.error} />}
        <button className="primary" disabled={mutation.isPending}>
          {mutation.isPending
            ? "Please wait…"
            : register
              ? "Create account"
              : "Sign in"}
        </button>
        {options.data?.registration_open && (
          <button
            type="button"
            onClick={() => {
              setRegister(!register);
              mutation.reset();
            }}
            disabled={mutation.isPending}
          >
            {register ? "Use an existing account" : "Create an account"}
          </button>
        )}
      </form>
    </main>
  );
}

function documentTheme(theme: "light" | "dark") {
  window.document.documentElement.dataset.theme = theme;
}

export default function Session({ children }: { children: ReactNode }) {
  const session = useQuery({
    queryKey: sessionKey,
    queryFn: ({ signal }) => restoreSession(signal),
    retry: false,
    refetchOnWindowFocus: "always",
    staleTime: Infinity,
  });
  useEffect(() => {
    window.addEventListener("researchlens-session-expired", clearSession);
    return () =>
      window.removeEventListener("researchlens-session-expired", clearSession);
  }, []);
  if (session.isPending) return <Pending>Restoring your workspace…</Pending>;
  if (session.error)
    return (
      <Failure error={session.error} retry={() => void session.refetch()} />
    );
  if (!session.data) return <SignIn />;
  return (
    <SessionContext.Provider value={session.data}>
      {children}
    </SessionContext.Provider>
  );
}
