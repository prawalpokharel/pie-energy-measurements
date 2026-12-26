//! Measurement variant of `examples/prefix-tree-kv-cache` (Pie 050ad95), modified
//! from the original under the Apache License 2.0 (see LICENSE and NOTICE).
//! Written with an AI coding assistant for the E2 energy runs. Not for upstream.
//!
//! The shipped example shares a fixed five-token root, so it avoids almost no
//! prefill. This variant takes the root, branch and leaf texts as input and
//! adds a `share` switch:
//!
//! - `share = true` prefills the root once, forks it per branch, appends the
//!   branch, then forks per leaf (what the shipped example does).
//! - `share = false` gives every leaf its own working set and prefills the same
//!   three chunks (root, branch, leaf) again.
//!
//! Both arms build every leaf first and then decode each leaf greedily. They
//! differ in prompt tokens submitted and in the number of prefill passes: 7 with
//! sharing (1 root, 2 branches, 4 leaves) and 12 without (3 chunks per leaf).
//! A client that sends each prompt in one pass would need only 4.

use inferlet::chat;
use inferlet::eta::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
struct Input {
    root: String,
    branches: Vec<String>,
    leaves: Vec<String>,
    #[serde(default = "default_num_tokens")]
    num_tokens: usize,
    #[serde(default = "default_share")]
    share: bool,
    #[serde(default)]
    ignore_eos: bool,
}

fn default_num_tokens() -> usize {
    32
}

fn default_share() -> bool {
    true
}

#[derive(Serialize)]
struct Leaf {
    label: String,
    tokens: Vec<u32>,
}

#[derive(Serialize)]
struct Output {
    share: bool,
    root_tokens: usize,
    prefill_tokens: usize,
    output_tokens: usize,
    leaves: Vec<Leaf>,
}

async fn append_tokens(ws: &WorkingSet, pipeline: &Pipeline, tokens: &[u32]) -> Result<i32> {
    if tokens.is_empty() {
        return Err("cannot append an empty token sequence".into());
    }
    let n = tokens.len() as u32;
    let token_input = Channel::from_iter(tokens.iter().map(|&token| token as i32));
    let embed_indptr = Channel::from([0u32, n]);
    let next_token = Channel::new([1], dtype::i32);

    let fwd = ForwardPass::new();
    fwd.embed(&token_input, &embed_indptr)?;
    fwd.state(&[ws], StateGeometry::folding())?;
    fwd.epilogue(move || {
        next_token.put(reshape(reduce_argmax(intrinsics::output(0, "logits")), [1]));
    });
    fwd.submit(pipeline).context("append chunk")?;
    next_token.take_host::<i32>().await
}

async fn generate(
    ws: &WorkingSet,
    pipeline: &Pipeline,
    first_token: i32,
    max_tokens: usize,
    stop_tokens: &[u32],
) -> Result<Vec<u32>> {
    if max_tokens == 0 {
        return Ok(Vec::new());
    }
    let mut generated = Vec::with_capacity(max_tokens);
    if stop_tokens.contains(&(first_token as u32)) {
        return Ok(generated);
    }
    generated.push(first_token as u32);
    if generated.len() >= max_tokens {
        return Ok(generated);
    }

    let token_in = Channel::from([first_token]);
    let embed_indptr = Channel::from([0u32, 1]);
    let token_out = Channel::new([1], dtype::i32).capacity(channel_capacity() as u32);

    let fwd = ForwardPass::new();
    fwd.embed(&token_in, &embed_indptr)?;
    fwd.state(&[ws], StateGeometry::folding())?;
    fwd.epilogue(move || {
        let token = reshape(reduce_argmax(intrinsics::output(0, "logits")), [1]);
        token_in.put(&token);
        token_out.put(&token);
    });

    let budget = max_tokens - generated.len();
    run_ahead(pipeline, &fwd, budget, async || {
        let token = token_out.take_host::<i32>().await? as u32;
        if stop_tokens.contains(&token) {
            return Ok(ControlFlow::Break(()));
        }
        generated.push(token);
        Ok(ControlFlow::Continue(()))
    })
    .await?;
    Ok(generated)
}

#[inferlet::main]
async fn main(input: Input) -> Result<Output> {
    let root_tokens = model::encode(&input.root);
    let branch_tokens: Vec<Vec<u32>> = input.branches.iter().map(|s| model::encode(s)).collect();
    let leaf_tokens: Vec<Vec<u32>> = input.leaves.iter().map(|s| model::encode(s)).collect();
    if root_tokens.is_empty() || branch_tokens.is_empty() || leaf_tokens.is_empty() {
        return Err("root, branches and leaves must all be non-empty".into());
    }
    let stop_tokens = if input.ignore_eos {
        Vec::new()
    } else {
        chat::stop_tokens()
    };

    let build = Pipeline::new();
    let mut prefill_tokens = 0usize;
    let mut built: Vec<(String, WorkingSet, i32)> = Vec::new();
    // Kept alive until decoding ends, so forked leaves never outlive their root.
    let mut root_keep: Option<WorkingSet> = None;

    if input.share {
        let root = WorkingSet::new();
        append_tokens(&root, &build, &root_tokens).await?;
        prefill_tokens += root_tokens.len();
        for (bi, bt) in branch_tokens.iter().enumerate() {
            let branch = root.fork(&build)?;
            append_tokens(&branch, &build, bt).await?;
            prefill_tokens += bt.len();
            for (li, lt) in leaf_tokens.iter().enumerate() {
                let leaf = branch.fork(&build)?;
                let first = append_tokens(&leaf, &build, lt).await?;
                prefill_tokens += lt.len();
                built.push((format!("b{bi}-l{li}"), leaf, first));
            }
        }
        root_keep = Some(root);
    } else {
        for (bi, bt) in branch_tokens.iter().enumerate() {
            for (li, lt) in leaf_tokens.iter().enumerate() {
                let leaf = WorkingSet::new();
                append_tokens(&leaf, &build, &root_tokens).await?;
                append_tokens(&leaf, &build, bt).await?;
                let first = append_tokens(&leaf, &build, lt).await?;
                prefill_tokens += root_tokens.len() + bt.len() + lt.len();
                built.push((format!("b{bi}-l{li}"), leaf, first));
            }
        }
    }
    build.close();

    let mut leaves = Vec::with_capacity(built.len());
    let mut output_tokens = 0usize;
    for (label, ws, first) in built {
        // `run_ahead` closes its pipeline when the budget is spent.
        let leaf_pipeline = Pipeline::new();
        let tokens = generate(&ws, &leaf_pipeline, first, input.num_tokens, &stop_tokens).await?;
        output_tokens += tokens.len();
        leaves.push(Leaf { label, tokens });
    }
    drop(root_keep);

    Ok(Output {
        share: input.share,
        root_tokens: root_tokens.len(),
        prefill_tokens,
        output_tokens,
        leaves,
    })
}
