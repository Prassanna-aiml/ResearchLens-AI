import { useState } from "react";
import { Link } from "react-router-dom";
import { visualUrl } from "../../lib/api/research";
import type { VisualAsset } from "../../lib/api/contracts";

export default function VisualEvidence({ asset }: { asset: VisualAsset }) {
  const [failed, setFailed] = useState(false);
  return (
    <figure className="visual-evidence">
      {failed ? (
        <p role="status">The stored image is unavailable.</p>
      ) : (
        <img
          loading="lazy"
          src={visualUrl(asset.document_id, asset.asset_id)}
          onError={() => setFailed(true)}
          alt={
            asset.caption ||
            asset.label ||
            `Extracted ${asset.visual_type} from page ${asset.page_number}`
          }
        />
      )}
      <figcaption>
        <strong>{asset.label || asset.visual_type}</strong>
        {asset.caption && <p>{asset.caption}</p>}
        <Link
          to={`/reader/${encodeURIComponent(asset.document_id)}?page=${asset.page_number}`}
        >
          {asset.filename} · page {asset.page_number}
        </Link>
        {asset.section?.title && <p className="muted">{asset.section.title}</p>}
      </figcaption>
    </figure>
  );
}
