import { PageHeading } from "../../components/shared/States";
import { useWorkspace } from "../../stores/workspace";

export default function Settings() {
  const theme = useWorkspace((state) => state.theme);
  const setTheme = useWorkspace((state) => state.setTheme);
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
          Library metadata, selected papers and appearance are saved in this
          browser. Research history is kept for the current session.
        </p>
      </section>
    </>
  );
}
