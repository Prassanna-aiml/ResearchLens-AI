import { Link } from "react-router-dom";
import { paperTitle, useWorkspace } from "../../stores/workspace";

export default function PaperPicker({ maximum = 100 }: { maximum?: number }) {
  const library = useWorkspace((state) => state.library);
  const selected = useWorkspace((state) => state.selected);
  const toggle = useWorkspace((state) => state.togglePaper);
  return (
    <fieldset className="paper-picker">
      <legend>Research context ({selected.length} selected)</legend>
      {library.length === 0 && (
        <p>
          <Link to="/library">Add papers to the library</Link> to select a
          research context.
        </p>
      )}
      {library.map((paper) => (
        <label className="choice" key={paper.document_id}>
          <input
            type="checkbox"
            checked={selected.includes(paper.document_id)}
            disabled={
              !selected.includes(paper.document_id) &&
              selected.length >= maximum
            }
            onChange={() => toggle(paper.document_id)}
          />
          {paperTitle(paper)}
        </label>
      ))}
    </fieldset>
  );
}
