def populate_agentic_cases(builder):
    cases = [
        (
            builder.TRANSFORMER,
            "Explain how positional encodings are constructed.",
            "Positional encodings use sine and cosine functions of different frequencies.",
            "sine and cosine functions of different frequencies",
            None,
            "text_rag",
        ),
        (
            builder.TRANSFORMER,
            "Which optimizer was used during model training?",
            "The Adam optimizer was used.",
            "we used the adam optimizer",
            None,
            "text_rag",
        ),
        (
            builder.TPA,
            "Which dataset was used to pretrain the language models?",
            "The FineWeb-Edu 100B dataset.",
            "we pretrain our models using the fineweb-edu 100b dataset",
            None,
            "text_rag",
        ),
        (
            builder.TRANSFORMER,
            "Describe the architecture shown in Figure 1.",
            "Figure 1 illustrates the Transformer architecture.",
            "The Transformer - model architecture.",
            "Figure 1",
            "multimodal_rag",
        ),
        (
            builder.TRANSFORMER,
            "Which translation benchmarks are shown in Table 2?",
            "English-to-German and English-to-French newstest2014.",
            "English-to-German and English-to-French newstest2014 tests",
            "Table 2",
            "multimodal_rag",
        ),
        (
            builder.TPA,
            "What decoding process is illustrated in Figure 2?",
            "FlashTPA decoding data flow.",
            "Data flow diagram for FlashTPA Decoding.",
            "Figure 2",
            "multimodal_rag",
        ),
    ]

    for index, item in enumerate(cases, start=1):
        document_id, question, answer, reference, label, tool = item

        case_id = f"AGT-{index:03d}"
        evidence_id = f"{case_id}-E01"

        if label is None:
            evidence = builder.text_evidence(
                evidence_id,
                document_id,
                reference,
            )
        else:
            evidence = builder.visual_evidence(
                evidence_id,
                document_id,
                label,
                reference,
            )

        builder.add_case(
            case_id=case_id,
            task="agentic",
            difficulty="medium",
            question=question,
            document_ids=[document_id],
            reference_answer=answer,
            evidence=[evidence],
            expected_claims=[
                builder.claim(
                    f"{case_id}-C01",
                    answer,
                    [evidence_id],
                )
            ],
            expected_tool=tool,
            tags=["agentic_routing", tool],
        )
