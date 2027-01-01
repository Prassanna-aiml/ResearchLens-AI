def populate_text_cases(builder):
    cases = [
        (
            builder.TRANSFORMER,
            "What is the fundamental architecture proposed in the paper?",
            "The Transformer is based solely on attention mechanisms.",
            "based solely on attention mechanisms",
            "easy",
            "architecture",
        ),
        (
            builder.TRANSFORMER,
            "How many layers are used in the original Transformer encoder?",
            "The encoder consists of six identical layers.",
            "a stack of N = 6 identical layers",
            "easy",
            "architecture",
        ),
        (
            builder.TRANSFORMER,
            "What is the dimensionality of the Transformer base model?",
            "The model dimension is 512.",
            "produce outputs of dimension dmodel = 512",
            "easy",
            "architecture",
        ),
        (
            builder.TRANSFORMER,
            "How many attention heads are used in the base Transformer?",
            "The base Transformer uses eight parallel attention heads.",
            "h = 8 parallel attention layers",
            "easy",
            "attention",
        ),
        (
            builder.TRANSFORMER,
            "Which activation function is used in the position-wise feed-forward network?",
            "The feed-forward network uses ReLU activation.",
            "with a ReLU activation in between",
            "medium",
            "feed_forward",
        ),
        (
            builder.TRANSFORMER,
            "What functions are used to construct positional encodings?",
            "Sine and cosine functions of different frequencies are used.",
            "sine and cosine functions of different frequencies",
            "medium",
            "positional_encoding",
        ),
        (
            builder.TRANSFORMER,
            "Which optimizer was used to train the Transformer?",
            "The Adam optimizer was used.",
            "We used the Adam optimizer",
            "easy",
            "training",
        ),
        (
            builder.TRANSFORMER,
            "What is the purpose of masking in decoder self-attention?",
            "Masking prevents positions from attending to subsequent positions.",
            "prevent positions from attending to subsequent positions",
            "medium",
            "attention_mask",
        ),
        (
            builder.TRANSFORMER,
            "What BLEU score did the Transformer achieve on English-to-German translation?",
            "The reported BLEU score is 28.4.",
            "28.4 BLEU",
            "medium",
            "experimental_results",
        ),
        (
            builder.TRANSFORMER,
            "What BLEU score did the Transformer achieve on English-to-French translation?",
            "The reported BLEU score is 41.8.",
            "bleu score of 41.8",
            "medium",
            "experimental_results",
        ),
        (
            builder.TPA,
            "What attention mechanism is proposed in the paper?",
            "Tensor Product Attention, abbreviated TPA.",
            "we propose tensor product attention (tpa)",
            "easy",
            "architecture",
        ),
        (
            builder.TPA,
            "What transformer architecture is introduced using TPA?",
            "The Tensor Product Attention Transformer, called T6.",
            "we introduce the tensor product attention transformer (t6)",
            "easy",
            "architecture",
        ),
        (
            builder.TPA,
            "Which tensors are represented using tensor product factors?",
            "The query, key and value tensors.",
            "the query, key, and value tensors for each attention head",
            "medium",
            "factorization",
        ),
        (
            builder.TPA,
            "Which positional embedding technique is compatible with TPA?",
            "Rotary Position Embedding, or RoPE.",
            "rotary position embedding (rope) is applied to the bq(xt) and bk(xt) factors",
            "medium",
            "positional_encoding",
        ),
        (
            builder.TPA,
            "What decoding implementation is introduced for TPA?",
            "FlashTPA Decoding.",
            "we introduce flashtpa decoding. this algorithm is optimized",
            "easy",
            "decoding",
        ),
        (
            builder.TPA,
            "Which dataset is used for the reported language model training experiments?",
            "The FineWeb-Edu 100B dataset.",
            "we pretrain our models using the fineweb-edu 100b dataset",
            "easy",
            "training",
        ),
        (
            builder.TPA,
            "What is the parameter count of the medium-sized experimental model?",
            "Approximately 353 million parameters.",
            "for the medium-size (353m) models",
            "easy",
            "experimental_setup",
        ),
        (
            builder.TPA,
            "What is the parameter count of the XL experimental model?",
            "Approximately 1.5 billion parameters.",
            "xl-size (1.5b) models",
            "easy",
            "experimental_setup",
        ),
        (
            builder.TPA,
            "What do RQ, RK and RV denote in the attention comparison?",
            "The ranks for queries, keys and values, respectively.",
            "denote the ranks for queries, keys, and values",
            "medium",
            "factorization",
        ),
        (
            builder.TPA,
            "What are the two factors to which RoPE is applied in Figure 1?",
            "The BQ and BK factors.",
            "rotary position embedding (rope) is applied to the bq(xt) and bk(xt) factors",
            "medium",
            "positional_encoding",
        ),
    ]

    pages = [1, 3, 3, 5, 5, 6, 7, 3, 1, 1, 1, 1, 2, 2, 7, 8, 9, 9, 6, 2]

    for index, item in enumerate(cases, start=1):
        document_id, question, answer, reference, difficulty, tag = item

        case_id = f"TXT-{index:03d}"
        evidence_id = f"{case_id}-E01"

        evidence = builder.text_evidence(
            evidence_id,
            document_id,
            reference,
            page_number=pages[index - 1],
        )

        builder.add_case(
            case_id=case_id,
            task="text",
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
            tags=["text_retrieval", tag],
        )
