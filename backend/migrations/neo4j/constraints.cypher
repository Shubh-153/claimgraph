// Neo4j 5 uniqueness constraints and lookup indexes for ClaimGraph

CREATE CONSTRAINT paper_arxiv_id_unique IF NOT EXISTS
FOR (p:Paper) REQUIRE p.arxiv_id IS UNIQUE;

CREATE CONSTRAINT claim_id_unique IF NOT EXISTS
FOR (c:Claim) REQUIRE c.claim_id IS UNIQUE;

CREATE CONSTRAINT method_canonical_unique IF NOT EXISTS
FOR (m:Method) REQUIRE m.canonical_name IS UNIQUE;

CREATE CONSTRAINT dataset_canonical_unique IF NOT EXISTS
FOR (d:Dataset) REQUIRE d.canonical_name IS UNIQUE;

CREATE CONSTRAINT metric_name_unique IF NOT EXISTS
FOR (met:Metric) REQUIRE met.name IS UNIQUE;

CREATE INDEX claim_type_idx IF NOT EXISTS
FOR (c:Claim) ON (c.claim_type);
