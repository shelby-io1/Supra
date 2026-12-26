"""Built-in Computer Science reference corpus and 50-question golden RAG evaluation set."""

from __future__ import annotations

from typing import Any, Dict, List

CS_CORPUS_DOCS: List[Dict[str, str]] = [
    {
        "filename": "cs_dsa.md",
        "content": (
            "# Data Structures and Algorithms\n\n"
            "Binary Search locates a target in a sorted array by halving the search interval each step, "
            "achieving O(log n) worst-case time complexity and O(1) iterative space complexity.\n\n"
            "Merge Sort is a divide-and-conquer sorting algorithm that guarantees O(n log n) time complexity "
            "in best, average, and worst cases, is stable, and requires O(n) auxiliary space.\n\n"
            "Quick Sort partitions an array around a pivot with O(n log n) average time complexity, "
            "O(n^2) worst-case time when pivots are poorly chosen, and O(log n) average recursion stack space.\n\n"
            "Hash Tables map keys to buckets using a hash function, providing O(1) average time for lookup, "
            "insertion, and deletion. Collisions are resolved via separate chaining or open addressing.\n\n"
            "Breadth-First Search (BFS) explores a graph level by level using a FIFO queue and finds the "
            "shortest path in an unweighted graph in O(V + E) time.\n\n"
            "Depth-First Search (DFS) explores as far as possible along each branch using a stack or recursion "
            "in O(V + E) time and is used for topological sorting and cycle detection.\n\n"
            "Dijkstra's Algorithm computes single-source shortest paths in weighted graphs with non-negative "
            "edge weights in O((V + E) log V) time using a binary min-heap priority queue.\n\n"
            "Dynamic Programming solves problems with optimal substructure and overlapping subproblems "
            "using either top-down memoization or bottom-up tabulation.\n\n"
            "A Binary Heap is a complete binary tree satisfying the heap property; insertion and extract-min "
            "both take O(log n) time while peek takes O(1) time.\n\n"
            "An AVL Tree is a self-balancing binary search tree where the balance factor of every node "
            "(height difference between left and right subtrees) is strictly in {-1, 0, +1}, ensuring O(log n) search."
        ),
    },
    {
        "filename": "cs_os.md",
        "content": (
            "# Operating Systems\n\n"
            "A Process is an executing program with its own isolated virtual address space, whereas a Thread "
            "is a lightweight unit of execution that shares memory and file descriptors with sibling threads in the same process.\n\n"
            "A Deadlock occurs when four Coffman conditions hold simultaneously: Mutual Exclusion, Hold and Wait, "
            "No Preemption, and Circular Wait.\n\n"
            "The Banker's Algorithm is a deadlock avoidance algorithm that tests whether granting a resource request "
            "leaves the system in a safe state.\n\n"
            "Virtual Memory separates logical addresses from physical RAM using paging. The Translation Lookaside Buffer "
            "(TLB) is a fast hardware cache that speeds up virtual-to-physical page table translations.\n\n"
            "A Page Fault occurs when a program accesses a virtual memory page not currently loaded in physical RAM, "
            "triggering the OS to fetch it from disk.\n\n"
            "Thrashing happens when a system spends more time swapping pages between RAM and disk than executing "
            "actual instructions due to insufficient working-set frames.\n\n"
            "Round-Robin CPU scheduling assigns each ready process a fixed time quantum in cyclic order, "
            "preventing starvation and ensuring fair response times.\n\n"
            "A Mutex is a binary locking primitive with ownership (only the locking thread can unlock it), "
            "while a Semaphore is a signaling counter supporting wait (P) and signal (V) operations across threads.\n\n"
            "A Context Switch saves the CPU registers and program counter of the currently running process into its "
            "Process Control Block (PCB) and restores the state of the next scheduled process.\n\n"
            "Copy-on-Write (CoW) allows parent and child processes after fork() to share read-only physical memory pages "
            "until either process modifies a page, at which point a private copy is allocated."
        ),
    },
    {
        "filename": "cs_dbms.md",
        "content": (
            "# Database Management Systems\n\n"
            "ACID properties guarantee reliable database transactions: Atomicity (all or nothing), Consistency "
            "(valid state transitions), Isolation (concurrent transactions do not interfere), and Durability (committed data survives crashes).\n\n"
            "B+ Trees are the standard disk-based database index structure; all record pointers live in linked leaf nodes, "
            "enabling O(log n) point lookups and fast sequential range scans.\n\n"
            "First Normal Form (1NF) requires atomic column values with no repeating groups. Second Normal Form (2NF) "
            "removes partial dependencies on a composite primary key. Third Normal Form (3NF) removes transitive dependencies.\n\n"
            "A Primary Key uniquely identifies every row in a table and cannot be NULL, while a Foreign Key enforces "
            "referential integrity by referencing a primary or unique key in another table.\n\n"
            "Write-Ahead Logging (WAL) writes transaction modifications to a sequential log on disk before updating "
            "the actual data pages, ensuring crash recovery and durability.\n\n"
            "MVCC (Multi-Version Concurrency Control) keeps multiple timestamped versions of a row so readers do not "
            "block writers and writers do not block readers.\n\n"
            "SQL INNER JOIN returns only rows with matching keys in both tables, whereas LEFT JOIN returns all rows "
            "from the left table plus matching rows (or NULLs) from the right table.\n\n"
            "The CAP Theorem states that a distributed data store can simultaneously guarantee at most two of three "
            "properties during a network partition: Consistency, Availability, and Partition Tolerance.\n\n"
            "Database Sharding horizontally partitions rows of a large table across multiple independent servers "
            "using a shard key to scale write throughput and storage.\n\n"
            "Phantom Read is a concurrency anomaly where a transaction re-executes a range query and sees new rows "
            "inserted by another committed transaction; Serializable isolation prevents phantom reads."
        ),
    },
    {
        "filename": "cs_networks.md",
        "content": (
            "# Computer Networks\n\n"
            "The OSI Model has 7 layers from bottom to top: Physical, Data Link, Network, Transport, Session, "
            "Presentation, and Application.\n\n"
            "TCP (Transmission Control Protocol) is connection-oriented and reliable, establishing sessions via a "
            "three-way handshake (SYN, SYN-ACK, ACK) and providing flow control and congestion control.\n\n"
            "UDP (User Datagram Protocol) is connectionless with minimal header overhead and no delivery guarantees, "
            "making it ideal for real-time video streaming, gaming, and DNS lookups.\n\n"
            "DNS (Domain Name System) translates human-readable domain names like example.com into IP addresses "
            "through recursive resolvers, root servers, TLD servers, and authoritative nameservers.\n\n"
            "ARP (Address Resolution Protocol) maps a known IPv4 address on a local network to its corresponding "
            "48-bit MAC hardware address.\n\n"
            "HTTPS secures HTTP traffic using TLS (Transport Layer Security), which uses asymmetric cryptography "
            "during the handshake to exchange a shared symmetric session key for fast encrypted data transfer.\n\n"
            "HTTP status code 200 means OK, 301 means Moved Permanently, 401 means Unauthorized, 403 means Forbidden, "
            "404 means Not Found, and 500 means Internal Server Error.\n\n"
            "NAT (Network Address Translation) maps private LAN IP addresses to a shared public IPv4 address at the "
            "router boundary to conserve public IPv4 space.\n\n"
            "BGP (Border Gateway Protocol) is the inter-domain routing protocol that exchanges reachability information "
            "between Autonomous Systems across the public Internet.\n\n"
            "TCP Congestion Control uses Slow Start (exponential congestion window growth), Congestion Avoidance "
            "(linear growth after ssthresh), and Fast Retransmit / Fast Recovery on triple duplicate ACKs."
        ),
    },
    {
        "filename": "cs_ai_supra.md",
        "content": (
            "# AI, Transformers, and Supra Architecture\n\n"
            "Scaled Dot-Product Attention computes softmax((Q * K^T) / sqrt(d_k)) * V, where dividing by sqrt(d_k) "
            "prevents dot products from growing too large and pushing softmax into tiny-gradient saturation regions.\n\n"
            "Causal Masking applies a lower-triangular mask to attention logits so that token t can only attend to "
            "positions <= t, preserving autoregressive language modeling.\n\n"
            "KV-Caching stores previously computed Key (K) and Value (V) tensors per Transformer layer during "
            "autoregressive decoding so each new token only attends against cached history instead of recomputing all prior tokens.\n\n"
            "Retrieval-Augmented Generation (RAG) retrieves relevant external document chunks at query time and injects "
            "them into the LLM prompt to ground answers in up-to-date, verifiable sources and reduce hallucinations.\n\n"
            "Cosine Similarity measures the angle between two L2-normalized embedding vectors as their dot product "
            "(range -1 to +1), capturing semantic similarity independent of vector magnitude.\n\n"
            "BM25 is a probabilistic lexical ranking function based on term frequency (TF), inverse document frequency "
            "(IDF), and document length normalization controlled by parameters k1 and b.\n\n"
            "Hybrid Retrieval combines dense vector cosine similarity with sparse BM25 lexical scoring so queries "
            "benefit from both semantic understanding and exact keyword/acronym matching.\n\n"
            "Mean Reciprocal Rank (MRR) evaluates retrieval quality as the average of 1/rank for the first relevant "
            "chunk returned per query, rewarding systems that place the best evidence at rank 1.\n\n"
            "The Model Context Protocol (MCP) is an open standard allowing AI models and agents to discover and invoke "
            "external tools, resources, and prompts through a unified JSON-RPC interface.\n\n"
            "Supra is a local full-stack AI engineering workbench combining a from-scratch PyTorch mini-GPT engine, "
            "a FastAPI server, a from-scratch NumPy + BM25 RAG pipeline powered by Ollama, and a React + Vite Studio."
        ),
    },
]

# Exactly 50 golden evaluation questions (10 per domain)
GOLDEN_EVAL_SET: List[Dict[str, Any]] = [
    # --- DSA (10) ---
    {
        "id": "dsa-01",
        "category": "DSA",
        "question": "What is the worst-case time complexity of Binary Search?",
        "expected_source": "cs_dsa.md",
        "expected_keywords": ["o(log n)", "sorted", "halving"],
        "reference_answer": "Binary Search has O(log n) worst-case time complexity on a sorted array by halving the search interval.",
    },
    {
        "id": "dsa-02",
        "category": "DSA",
        "question": "Is Merge Sort stable and what is its auxiliary space complexity?",
        "expected_source": "cs_dsa.md",
        "expected_keywords": ["stable", "o(n)", "o(n log n)"],
        "reference_answer": "Merge Sort is stable, guarantees O(n log n) time, and requires O(n) auxiliary space.",
    },
    {
        "id": "dsa-03",
        "category": "DSA",
        "question": "When does Quick Sort degrade to O(n^2) time complexity?",
        "expected_source": "cs_dsa.md",
        "expected_keywords": ["pivot", "o(n^2)", "worst-case"],
        "reference_answer": "Quick Sort degrades to O(n^2) worst-case time when pivots are poorly chosen.",
    },
    {
        "id": "dsa-04",
        "category": "DSA",
        "question": "How are hash collisions resolved in Hash Tables?",
        "expected_source": "cs_dsa.md",
        "expected_keywords": ["separate chaining", "open addressing"],
        "reference_answer": "Hash table collisions are resolved via separate chaining or open addressing.",
    },
    {
        "id": "dsa-05",
        "category": "DSA",
        "question": "Which data structure does BFS use and what shortest path problem does it solve?",
        "expected_source": "cs_dsa.md",
        "expected_keywords": ["queue", "unweighted", "shortest path"],
        "reference_answer": "BFS uses a FIFO queue and finds the shortest path in an unweighted graph in O(V + E) time.",
    },
    {
        "id": "dsa-06",
        "category": "DSA",
        "question": "What are two common applications of Depth-First Search (DFS)?",
        "expected_source": "cs_dsa.md",
        "expected_keywords": ["topological", "cycle"],
        "reference_answer": "DFS is commonly used for topological sorting and cycle detection.",
    },
    {
        "id": "dsa-07",
        "category": "DSA",
        "question": "What edge weight constraint does Dijkstra's Algorithm require?",
        "expected_source": "cs_dsa.md",
        "expected_keywords": ["non-negative", "priority queue", "min-heap"],
        "reference_answer": "Dijkstra's Algorithm requires non-negative edge weights and runs in O((V + E) log V) with a min-heap.",
    },
    {
        "id": "dsa-08",
        "category": "DSA",
        "question": "What two properties characterize Dynamic Programming problems?",
        "expected_source": "cs_dsa.md",
        "expected_keywords": ["optimal substructure", "overlapping subproblems"],
        "reference_answer": "Dynamic Programming applies to problems with optimal substructure and overlapping subproblems.",
    },
    {
        "id": "dsa-09",
        "category": "DSA",
        "question": "What are the time complexities of peek and extract-min in a Binary Heap?",
        "expected_source": "cs_dsa.md",
        "expected_keywords": ["o(1)", "o(log n)", "heap"],
        "reference_answer": "In a Binary Heap, peek takes O(1) time while insertion and extract-min take O(log n) time.",
    },
    {
        "id": "dsa-10",
        "category": "DSA",
        "question": "What balance factor invariant does an AVL Tree maintain?",
        "expected_source": "cs_dsa.md",
        "expected_keywords": ["-1, 0, +1", "balance factor", "height"],
        "reference_answer": "An AVL Tree keeps every node's balance factor (left-right height difference) in {-1, 0, +1}.",
    },
    # --- OS (10) ---
    {
        "id": "os-01",
        "category": "OS",
        "question": "How does a Thread differ from a Process in terms of memory?",
        "expected_source": "cs_os.md",
        "expected_keywords": ["isolated", "shares memory", "address space"],
        "reference_answer": "A process has its own isolated virtual address space, whereas threads share memory and file descriptors within the same process.",
    },
    {
        "id": "os-02",
        "category": "OS",
        "question": "What are the four Coffman conditions required for a Deadlock?",
        "expected_source": "cs_os.md",
        "expected_keywords": ["mutual exclusion", "hold and wait", "no preemption", "circular wait"],
        "reference_answer": "Mutual Exclusion, Hold and Wait, No Preemption, and Circular Wait.",
    },
    {
        "id": "os-03",
        "category": "OS",
        "question": "What does the Banker's Algorithm check before granting resources?",
        "expected_source": "cs_os.md",
        "expected_keywords": ["safe state", "deadlock avoidance"],
        "reference_answer": "The Banker's Algorithm tests whether granting a resource request leaves the system in a safe state.",
    },
    {
        "id": "os-04",
        "category": "OS",
        "question": "What is the role of the TLB in Virtual Memory?",
        "expected_source": "cs_os.md",
        "expected_keywords": ["translation lookaside buffer", "cache", "page table"],
        "reference_answer": "The TLB is a fast hardware cache that speeds up virtual-to-physical page table translations.",
    },
    {
        "id": "os-05",
        "category": "OS",
        "question": "What triggers a Page Fault?",
        "expected_source": "cs_os.md",
        "expected_keywords": ["physical ram", "disk", "virtual memory"],
        "reference_answer": "A page fault occurs when a program accesses a virtual page not currently loaded in physical RAM.",
    },
    {
        "id": "os-06",
        "category": "OS",
        "question": "What causes Thrashing in an operating system?",
        "expected_source": "cs_os.md",
        "expected_keywords": ["swapping", "working-set", "frames"],
        "reference_answer": "Thrashing occurs when the OS spends more time swapping pages than executing instructions due to insufficient working-set frames.",
    },
    {
        "id": "os-07",
        "category": "OS",
        "question": "How does Round-Robin CPU scheduling prevent starvation?",
        "expected_source": "cs_os.md",
        "expected_keywords": ["time quantum", "cyclic", "starvation"],
        "reference_answer": "Round-Robin assigns each ready process a fixed time quantum in cyclic order.",
    },
    {
        "id": "os-08",
        "category": "OS",
        "question": "What is the key difference between a Mutex and a Semaphore?",
        "expected_source": "cs_os.md",
        "expected_keywords": ["ownership", "signaling", "counter"],
        "reference_answer": "A Mutex is a binary lock with thread ownership, while a Semaphore is a signaling counter with wait and signal operations.",
    },
    {
        "id": "os-09",
        "category": "OS",
        "question": "Where is a process's CPU state saved during a Context Switch?",
        "expected_source": "cs_os.md",
        "expected_keywords": ["process control block", "pcb", "registers"],
        "reference_answer": "CPU registers and program counter are saved into the process's Process Control Block (PCB).",
    },
    {
        "id": "os-10",
        "category": "OS",
        "question": "How does Copy-on-Write optimize fork()?",
        "expected_source": "cs_os.md",
        "expected_keywords": ["share", "read-only", "modifies"],
        "reference_answer": "Copy-on-Write lets parent and child share read-only physical pages until either modifies a page.",
    },
    # --- DBMS (10) ---
    {
        "id": "dbms-01",
        "category": "DBMS",
        "question": "What do the four letters in ACID stand for?",
        "expected_source": "cs_dbms.md",
        "expected_keywords": ["atomicity", "consistency", "isolation", "durability"],
        "reference_answer": "Atomicity, Consistency, Isolation, and Durability.",
    },
    {
        "id": "dbms-02",
        "category": "DBMS",
        "question": "Why are B+ Trees preferred for database range scans?",
        "expected_source": "cs_dbms.md",
        "expected_keywords": ["linked leaf", "range scans", "o(log n)"],
        "reference_answer": "In a B+ Tree all record pointers live in linked leaf nodes, enabling fast sequential range scans.",
    },
    {
        "id": "dbms-03",
        "category": "DBMS",
        "question": "What dependencies do 2NF and 3NF eliminate?",
        "expected_source": "cs_dbms.md",
        "expected_keywords": ["partial dependencies", "transitive dependencies"],
        "reference_answer": "2NF removes partial dependencies on a composite primary key, and 3NF removes transitive dependencies.",
    },
    {
        "id": "dbms-04",
        "category": "DBMS",
        "question": "How does a Foreign Key differ from a Primary Key?",
        "expected_source": "cs_dbms.md",
        "expected_keywords": ["uniquely identifies", "null", "referential integrity"],
        "reference_answer": "A Primary Key uniquely identifies rows and cannot be NULL; a Foreign Key enforces referential integrity across tables.",
    },
    {
        "id": "dbms-05",
        "category": "DBMS",
        "question": "How does Write-Ahead Logging (WAL) guarantee durability?",
        "expected_source": "cs_dbms.md",
        "expected_keywords": ["sequential log", "before updating", "crash recovery"],
        "reference_answer": "WAL writes changes to a sequential disk log before updating data pages, ensuring crash recovery and durability.",
    },
    {
        "id": "dbms-06",
        "category": "DBMS",
        "question": "What concurrency advantage does MVCC provide?",
        "expected_source": "cs_dbms.md",
        "expected_keywords": ["multiple", "versions", "readers do not block writers"],
        "reference_answer": "MVCC stores multiple row versions so readers do not block writers and writers do not block readers.",
    },
    {
        "id": "dbms-07",
        "category": "DBMS",
        "question": "What is the difference between SQL INNER JOIN and LEFT JOIN?",
        "expected_source": "cs_dbms.md",
        "expected_keywords": ["matching keys", "all rows from the left", "null"],
        "reference_answer": "INNER JOIN returns only matching rows, while LEFT JOIN returns all left-table rows with NULLs for unmatched right rows.",
    },
    {
        "id": "dbms-08",
        "category": "DBMS",
        "question": "What does the CAP Theorem state about distributed databases?",
        "expected_source": "cs_dbms.md",
        "expected_keywords": ["consistency", "availability", "partition tolerance"],
        "reference_answer": "During a network partition, a distributed store can guarantee at most two of Consistency, Availability, and Partition Tolerance.",
    },
    {
        "id": "dbms-09",
        "category": "DBMS",
        "question": "How does Database Sharding scale storage and writes?",
        "expected_source": "cs_dbms.md",
        "expected_keywords": ["horizontally partitions", "shard key", "servers"],
        "reference_answer": "Sharding horizontally partitions rows across multiple independent servers using a shard key.",
    },
    {
        "id": "dbms-10",
        "category": "DBMS",
        "question": "What is a Phantom Read and which isolation level prevents it?",
        "expected_source": "cs_dbms.md",
        "expected_keywords": ["range query", "new rows", "serializable"],
        "reference_answer": "A phantom read occurs when re-running a range query returns newly inserted committed rows; Serializable isolation prevents it.",
    },
    # --- Networks (10) ---
    {
        "id": "net-01",
        "category": "Networks",
        "question": "List the 7 layers of the OSI Model from bottom to top.",
        "expected_source": "cs_networks.md",
        "expected_keywords": ["physical", "data link", "network", "transport", "application"],
        "reference_answer": "Physical, Data Link, Network, Transport, Session, Presentation, and Application.",
    },
    {
        "id": "net-02",
        "category": "Networks",
        "question": "What packets are exchanged during the TCP three-way handshake?",
        "expected_source": "cs_networks.md",
        "expected_keywords": ["syn", "syn-ack", "ack"],
        "reference_answer": "TCP establishes a connection via SYN, SYN-ACK, and ACK.",
    },
    {
        "id": "net-03",
        "category": "Networks",
        "question": "Why is UDP used for real-time gaming and DNS instead of TCP?",
        "expected_source": "cs_networks.md",
        "expected_keywords": ["connectionless", "minimal header", "real-time"],
        "reference_answer": "UDP is connectionless with minimal header overhead, making it fast for real-time streaming, gaming, and DNS.",
    },
    {
        "id": "net-04",
        "category": "Networks",
        "question": "What is the purpose of DNS?",
        "expected_source": "cs_networks.md",
        "expected_keywords": ["domain names", "ip addresses", "recursive"],
        "reference_answer": "DNS translates human-readable domain names into IP addresses.",
    },
    {
        "id": "net-05",
        "category": "Networks",
        "question": "What does ARP map on a local network?",
        "expected_source": "cs_networks.md",
        "expected_keywords": ["ipv4", "mac", "48-bit"],
        "reference_answer": "ARP maps a known IPv4 address on a local network to its 48-bit MAC hardware address.",
    },
    {
        "id": "net-06",
        "category": "Networks",
        "question": "How does TLS combine asymmetric and symmetric encryption in HTTPS?",
        "expected_source": "cs_networks.md",
        "expected_keywords": ["asymmetric", "symmetric", "session key"],
        "reference_answer": "TLS uses asymmetric cryptography during the handshake to exchange a shared symmetric session key for fast data encryption.",
    },
    {
        "id": "net-07",
        "category": "Networks",
        "question": "What is the difference between HTTP status codes 401 and 403?",
        "expected_source": "cs_networks.md",
        "expected_keywords": ["401", "unauthorized", "403", "forbidden"],
        "reference_answer": "401 means Unauthorized and 403 means Forbidden.",
    },
    {
        "id": "net-08",
        "category": "Networks",
        "question": "Why is NAT used at router boundaries?",
        "expected_source": "cs_networks.md",
        "expected_keywords": ["private", "public ipv4", "conserve"],
        "reference_answer": "NAT maps private LAN IP addresses to a shared public IPv4 address to conserve public IPv4 space.",
    },
    {
        "id": "net-09",
        "category": "Networks",
        "question": "What is BGP responsible for on the Internet?",
        "expected_source": "cs_networks.md",
        "expected_keywords": ["inter-domain", "autonomous systems", "reachability"],
        "reference_answer": "BGP exchanges routing reachability information between Autonomous Systems across the Internet.",
    },
    {
        "id": "net-10",
        "category": "Networks",
        "question": "What are the main phases of TCP Congestion Control?",
        "expected_source": "cs_networks.md",
        "expected_keywords": ["slow start", "congestion avoidance", "fast retransmit"],
        "reference_answer": "Slow Start, Congestion Avoidance, and Fast Retransmit / Fast Recovery.",
    },
    # --- AI & Supra (10) ---
    {
        "id": "ai-01",
        "category": "AI & Supra",
        "question": "Why does Scaled Dot-Product Attention divide by sqrt(d_k)?",
        "expected_source": "cs_ai_supra.md",
        "expected_keywords": ["sqrt(d_k)", "softmax", "saturation"],
        "reference_answer": "Dividing by sqrt(d_k) keeps dot products from growing too large and pushing softmax into tiny-gradient saturation.",
    },
    {
        "id": "ai-02",
        "category": "AI & Supra",
        "question": "How does Causal Masking preserve autoregressive generation?",
        "expected_source": "cs_ai_supra.md",
        "expected_keywords": ["lower-triangular", "positions <= t", "autoregressive"],
        "reference_answer": "Causal masking applies a lower-triangular mask so token t can only attend to positions <= t.",
    },
    {
        "id": "ai-03",
        "category": "AI & Supra",
        "question": "How does KV-Caching speed up autoregressive decoding?",
        "expected_source": "cs_ai_supra.md",
        "expected_keywords": ["key", "value", "cached", "recomputing"],
        "reference_answer": "KV-Caching stores past Key and Value tensors per layer so each new token reuses cached history instead of recomputing prior tokens.",
    },
    {
        "id": "ai-04",
        "category": "AI & Supra",
        "question": "Why do systems use Retrieval-Augmented Generation (RAG)?",
        "expected_source": "cs_ai_supra.md",
        "expected_keywords": ["ground", "verifiable", "hallucinations"],
        "reference_answer": "RAG retrieves relevant external document chunks at query time to ground answers in verifiable sources and reduce hallucinations.",
    },
    {
        "id": "ai-05",
        "category": "AI & Supra",
        "question": "How is Cosine Similarity computed for L2-normalized vectors?",
        "expected_source": "cs_ai_supra.md",
        "expected_keywords": ["dot product", "l2-normalized", "angle"],
        "reference_answer": "For L2-normalized vectors, cosine similarity is simply their dot product (measuring the angle between them).",
    },
    {
        "id": "ai-06",
        "category": "AI & Supra",
        "question": "What components make up the BM25 ranking formula?",
        "expected_source": "cs_ai_supra.md",
        "expected_keywords": ["term frequency", "inverse document frequency", "length normalization"],
        "reference_answer": "BM25 combines term frequency (TF), inverse document frequency (IDF), and document length normalization (k1 and b).",
    },
    {
        "id": "ai-07",
        "category": "AI & Supra",
        "question": "Why is Hybrid Retrieval better than dense-only or BM25-only search?",
        "expected_source": "cs_ai_supra.md",
        "expected_keywords": ["semantic", "exact keyword", "bm25"],
        "reference_answer": "Hybrid retrieval combines dense semantic cosine similarity with BM25 exact keyword/acronym matching.",
    },
    {
        "id": "ai-08",
        "category": "AI & Supra",
        "question": "How is Mean Reciprocal Rank (MRR) defined?",
        "expected_source": "cs_ai_supra.md",
        "expected_keywords": ["1/rank", "first relevant", "rank 1"],
        "reference_answer": "MRR is the average of 1/rank for the first relevant chunk returned per query.",
    },
    {
        "id": "ai-09",
        "category": "AI & Supra",
        "question": "What is the Model Context Protocol (MCP)?",
        "expected_source": "cs_ai_supra.md",
        "expected_keywords": ["open standard", "tools", "json-rpc"],
        "reference_answer": "MCP is an open standard allowing AI models and agents to discover and invoke external tools and resources via JSON-RPC.",
    },
    {
        "id": "ai-10",
        "category": "AI & Supra",
        "question": "What core components make up the Supra workbench?",
        "expected_source": "cs_ai_supra.md",
        "expected_keywords": ["pytorch", "fastapi", "rag", "ollama"],
        "reference_answer": "Supra combines a from-scratch PyTorch mini-GPT engine, FastAPI server, from-scratch NumPy + BM25 RAG powered by Ollama, and React + Vite Studio.",
    },
]
