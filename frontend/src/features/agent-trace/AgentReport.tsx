import type { z } from "zod";
import type { agent } from "../../lib/api/contracts";

export default function AgentReport({
  report,
}: {
  report: z.infer<typeof agent>;
}) {
  return (
    <details className="surface agent-report">
      <summary>Completed agent execution report</summary>
      <dl className="metadata">
        <dt>Intent</dt>
        <dd>{report.intent.replaceAll("_", " ")}</dd>
        <dt>Tool</dt>
        <dd>{report.tool.replaceAll("_", " ")}</dd>
        <dt>Evidence</dt>
        <dd>{report.evidence_status.replaceAll("_", " ")}</dd>
        <dt>Attempts</dt>
        <dd>
          {report.attempts} / {report.max_attempts}
        </dd>
        <dt>Final status</dt>
        <dd>{report.status.replaceAll("_", " ")}</dd>
      </dl>
      <p>{report.routing_reason}</p>
      <ol>
        {report.trace.map((event) => (
          <li key={event.sequence}>
            <strong>{event.node.replaceAll("_", " ")}</strong> · {event.action}
            <small>
              {" "}
              {event.attempt > 0 && ` · Attempt ${event.attempt}`} ·{" "}
              {event.duration_ms.toFixed(1)} ms
            </small>
          </li>
        ))}
      </ol>
    </details>
  );
}
