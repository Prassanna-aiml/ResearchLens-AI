import { useMutation } from "@tanstack/react-query";
import { Failure } from "../../components/shared/States";
import { signOut, useAccount } from "../auth/account-state";
import { PageHeading } from "../../components/shared/States";
import { useWorkspace } from "../../stores/workspace";

export default function Settings() {
  const theme = useWorkspace((state) => state.theme);
  const setTheme = useWorkspace((state) => state.setTheme);
  const account = useAccount();
  const logout = useMutation({ mutationFn: signOut });
  return (
    <>
      <PageHeading eyebrow="Workspace preferences" title="Settings" />
      <section className="surface">
        <h2>Appearance</h2>
        <label>
          Color theme
          <select
            value={theme}
            onChange={(event) =>
              setTheme(event.target.value === "dark" ? "dark" : "light")
            }
          >
            <option value="light">Light</option>
            <option value="dark">Dark</option>
          </select>
        </label>
      </section>
      <section className="surface">
        <h2>Workspace storage</h2>
        <p>
          Your library and saved answers belong to your account. This browser
          remembers your theme.
        </p>
      </section>
      <section className="surface">
        <h2>Account</h2>
        <p>Signed in as {account?.username}.</p>
        <button disabled={logout.isPending} onClick={() => logout.mutate()}>
          Sign out
        </button>
        {logout.error && <Failure error={logout.error} />}
      </section>
      <section className="surface">
        <h2>Provider data use</h2>
        <p>
          Research prompts, relevant excerpts and selected images are sent to
          Gemini for answers. Google may use inputs and outputs from unpaid
          services to improve its products. Use public or non-sensitive
          material. If the workspace uses Qdrant Cloud, that provider stores
          text and visual metadata alongside vectors.
        </p>
      </section>
    </>
  );
}
