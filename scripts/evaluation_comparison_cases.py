def populate_comparison_cases(builder):
    cases = [
        (
            "How do the primary attention mechanisms proposed by the two papers differ?",
            "architecture",
            "The Transformer is based on attention mechanisms.",
            "based solely on attention mechanisms",
            1,
            "TPA represents queries, keys and values using tensor decompositions.",
            "uses tensor decompositions to represent queries, keys, and values compactly",
            1,
        ),
        (
            "How do the two papers incorporate positional information?",
            "methodology",
            "The Transformer uses sinusoidal positional encodings.",
            "sine and cosine functions of different frequencies",
            6,
            "TPA supports rotary positional embeddings applied to query and key factors.",
            "rotary position embedding (rope) is applied to the bq(xt) and bk(xt) factors",
            2,
        ),
        (
            "What new model architectures are introduced by the two papers?",
            "contributions",
            "The first paper introduces the Transformer architecture.",
            "the transformer, based solely on attention mechanisms",
            1,
            "The second paper introduces the T6 architecture.",
            "we introduce the tensor product attention transformer (t6)",
            1,
        ),
        (
            "How do the two papers represent attention heads and their inputs?",
            "architecture",
            "The original Transformer uses eight parallel attention heads.",
            "h = 8 parallel attention layers",
            5,
            "TPA forms query, key and value tensors from factor matrices.",
            "the query, key, and value tensors for each attention head",
            2,
        ),
        (
            "How do the reported experimental tasks differ between the two papers?",
            "experimental_results",
            "The Transformer reports machine translation results.",
            "28.4 bleu on the wmt 2014 english- to-german translation task",
            1,
            "TPA reports language modeling experiments using FineWeb-Edu 100B.",
            "we pretrain our models using the fineweb-edu 100b dataset",
            8,
        ),
        (
            "How do the papers describe their respective approaches to sequence modeling?",
            "methodology",
            "The Transformer removes recurrence and convolutions.",
            "dispensing with recurrence and convolutions entirely",
            1,
            "TPA factorizes attention representations into contextual low-rank components.",
            "factorizing these representations into contextual low-rank components",
            1,
        ),
    ]

    for index, item in enumerate(cases, start=1):
        (
            question,
            dimension,
            answer_a,
            reference_a,
            page_a,
            answer_b,
            reference_b,
            page_b,
        ) = item

        case_id = f"CMP-{index:03d}"
        evidence_a = f"{case_id}-E01"
        evidence_b = f"{case_id}-E02"

        evidence = [
            builder.text_evidence(
                evidence_a,
                builder.TRANSFORMER,
                reference_a,
                page_number=page_a,
            ),
            builder.text_evidence(
                evidence_b,
                builder.TPA,
                reference_b,
                page_number=page_b,
            ),
        ]

        builder.add_case(
            case_id=case_id,
            task="comparison",
            difficulty="hard",
            question=question,
            document_ids=[
                builder.TRANSFORMER,
                builder.TPA,
            ],
            reference_answer=f"{answer_a} {answer_b}",
            evidence=evidence,
            expected_claims=[
                builder.claim(
                    f"{case_id}-C01",
                    answer_a,
                    [evidence_a],
                ),
                builder.claim(
                    f"{case_id}-C02",
                    answer_b,
                    [evidence_b],
                ),
            ],
            comparison_dimensions=[dimension],
            tags=[
                "multi_paper",
                "document_isolation",
                dimension,
            ],
        )
