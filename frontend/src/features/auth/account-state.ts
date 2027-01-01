import { createContext, useContext } from "react";
import { z } from "zod";
import { queryClient } from "../../app/query";
import { request } from "../../lib/api/client";
import { useWorkspace } from "../../stores/workspace";

export const account = z.object({ id: z.string(), username: z.string() });
export const sessionKey = ["account"];
export const SessionContext = createContext<z.infer<typeof account> | null>(
  null,
);

export const useAccount = () => useContext(SessionContext);

export function clearSession() {
  useWorkspace.getState().clearWorkspace();
  queryClient.setQueryData(sessionKey, null);
  const privateQueries = {
    predicate: (query: { queryKey: readonly unknown[] }) =>
      query.queryKey[0] !== sessionKey[0],
  };
  void queryClient.cancelQueries(privateQueries);
  queryClient.removeQueries(privateQueries);
  queryClient.getMutationCache().clear();
}

export async function signOut() {
  await request(
    "/auth/logout",
    z.object({ status: z.string() }),
    undefined,
    {},
  );
  clearSession();
}
