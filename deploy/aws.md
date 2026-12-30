# Deploying CaseCite on one EC2 server

A short, one-off deployment: start, check, take screenshots, delete.

| Resource | Setting |
|---|---|
| Region | ap-southeast-1, default VPC |
| Server | c7i.xlarge (4 vCPU, 8 GB), Ubuntu 24.04 |
| Disk | 30 GB gp3, deleted with the server |
| Firewall | inbound TCP 8000 from one IP address only; no SSH |
| Access | AWS Systems Manager, with a role holding only `AmazonSSMManagedInstanceCore` |
| Files | code, cases and saved vectors, in a private S3 bucket, fetched with short-lived links |
| Safety | the server terminates itself after six hours |

Steps
1. Create the bucket (public access blocked), role, security group.
2. Upload `git archive` of the code, `data/cases.zip` and `data/vectors.sqlite`.
3. Launch with `user-data.sh`.
4. Through Systems Manager: fetch the files; unpack the cases into `../split_rag_v5` and the vectors into
   `./data` (owned by user 1000); start with `docker-compose.aws.yml`.
5. Check `/api/health`, run a search, an explanation and the multi-agent tab; take screenshots.
6. Delete the server, security group, role and bucket, then confirm that nothing is left.

The embedding model and Qwen3.5-0.8B (about 1.3 GB together) are downloaded by the server on first start.

## What was run (2026-12-30)
On Amazon EC2, not Lambda: the app needs a long-running database and two model servers.

- Commands on the server went through Systems Manager (`AWS-RunShellScript`); there was no SSH.
- Start: `CASECITE_DATA=./data docker compose -f docker-compose.yml -f deploy/docker-compose.aws.yml --profile models up -d --build`
- With the saved vectors copied in, the app was healthy a few minutes after the start command.
- Measured with Qwen3.5-0.8B on 4 vCPUs, one example record: search 2 s, explanation 13 s, single agent 23 s,
  multi-agent 163 s (all five reports finished).
- Memory in use: language model 2.4 GB, embedding model 1.5 GB, app and database under 0.3 GB.
- Embeddings computed on the server matched the saved ones closely (cosine 0.9995 to 0.9997); two nearly tied
  diseases can still swap places.
