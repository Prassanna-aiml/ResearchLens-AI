import { fireEvent, render, screen } from "@testing-library/react";
import { expect, it } from "vitest";
import AnswerMarkdown from "../features/citations/AnswerMarkdown";
import { useWorkspace } from "../stores/workspace";

it("opens only known references and preserves citation-like text in code", () => {
  const source = {
    source_id: 1,
    document_id: "abc",
    filename: "paper.pdf",
    text: "Excerpt",
    page_number: 3,
    citation: "[1]",
  };
  render(
    <AnswerMarkdown
      text={"Evidence [1]. Unknown [2]. `[1]` <script>bad</script>"}
      sources={[source]}
    />,
  );
  fireEvent.click(screen.getByRole("button", { name: "Inspect source 1" }));
  expect(useWorkspace.getState().evidence).toEqual(source);
  expect(screen.queryByRole("button", { name: "Inspect source 2" })).toBeNull();
  expect(screen.getByText("[1]", { selector: "code" })).toBeVisible();
  expect(document.querySelector("script")).toBeNull();
});

it("renders mathematics and tables without loading external images", () => {
  const { container } = render(
    <AnswerMarkdown
      text={
        "Precision $p=1/2$.\n\n| Score |\n| --- |\n| 0.50 |\n\n![Remote figure](https://example.org/image.png)"
      }
      sources={[]}
    />,
  );
  expect(container.querySelector(".katex")).toBeInTheDocument();
  expect(screen.getByRole("columnheader", { name: "Score" })).toBeVisible();
  expect(screen.getByRole("cell", { name: "0.50" })).toBeVisible();
  expect(screen.queryByRole("img")).toBeNull();
});
