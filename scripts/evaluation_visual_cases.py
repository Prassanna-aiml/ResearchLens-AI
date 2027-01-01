def populate_visual_cases(builder):
    cases = [
        (
            builder.TRANSFORMER,
            "Figure 1",
            "The Transformer - model architecture.",
            "What architecture is illustrated in Figure 1?",
            "Figure 1 illustrates the Transformer model architecture.",
            "easy",
        ),
        (
            builder.TRANSFORMER,
            "Figure 2",
            "Multi-Head Attention consists of several attention layers running in parallel.",
            "How does Figure 2 describe multi-head attention?",
            "Multi-head attention consists of several attention layers operating in parallel.",
            "medium",
        ),
        (
            builder.TRANSFORMER,
            "Table 1",
            "Maximum path lengths, per-layer complexity and minimum number of sequential operations",
            "Which three computational properties are compared in Table 1?",
            "Maximum path length, per-layer complexity and minimum sequential operations.",
            "medium",
        ),
        (
            builder.TRANSFORMER,
            "Table 2",
            "English-to-German and English-to-French newstest2014 tests",
            "Which translation benchmarks are reported in Table 2?",
            "English-to-German and English-to-French newstest2014.",
            "easy",
        ),
        (
            builder.TRANSFORMER,
            "Figure 3",
            "following long-distance dependencies in the encoder self-attention in layer 5 of 6",
            "What attention behavior is illustrated in Figure 3?",
            "Long-distance dependencies in encoder self-attention in layer five of six.",
            "medium",
        ),
        (
            builder.TRANSFORMER,
            "Figure 4",
            "apparently involved in anaphora resolution",
            "What linguistic behavior do the attention heads in Figure 4 appear to exhibit?",
            "The attention heads appear to participate in anaphora resolution.",
            "medium",
        ),
        (
            builder.TPA,
            "Figure 1",
            "Rotary Position Embedding (RoPE) is applied",
            "What positional embedding technique is illustrated in Figure 1?",
            "Rotary Position Embedding, or RoPE.",
            "easy",
        ),
        (
            builder.TPA,
            "Figure 2",
            "Data flow diagram for FlashTPA Decoding.",
            "What computation does Figure 2 illustrate?",
            "The data flow for FlashTPA decoding.",
            "easy",
        ),
        (
            builder.TPA,
            "Figure 3",
            "The training loss of medium-size (353M), large-size (773M) as well as XL-size (1.5B) models",
            "Which model sizes are included in the training loss comparison in Figure 3?",
            "Medium 353M, large 773M and XL 1.5B models.",
            "medium",
        ),
        (
            builder.TPA,
            "Figure 5",
            "Each subfigure corresponds to a different batch size.",
            "What distinguishes the subfigures in the decoding time comparison in Figure 5?",
            "Each subfigure represents a different batch size.",
            "medium",
        ),
        (
            builder.TPA,
            "Table 10",
            "The architecture hyper-parameters for different models.",
            "What information is presented in Table 10?",
            "Architecture hyperparameters for different models.",
            "easy",
        ),
        (
            builder.TPA,
            "Figure 10",
            "The training loss, validation loss and validation perplexity curves",
            "Which three evaluation curves are presented in Figure 10?",
            "Training loss, validation loss and validation perplexity.",
            "medium",
        ),
    ]

    for index, item in enumerate(cases, start=1):
        document_id, label, reference, question, answer, difficulty = item

        case_id = f"VIS-{index:03d}"
        evidence_id = f"{case_id}-E01"

        evidence = builder.visual_evidence(
            evidence_id,
            document_id,
            label,
            reference,
        )

        builder.add_case(
            case_id=case_id,
            task="multimodal",
            difficulty=difficulty,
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
            tags=[
                "visual_retrieval",
                "explicit_reference",
                "caption_grounded",
            ],
        )
