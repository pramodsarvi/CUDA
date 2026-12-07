# Module 40 exercises

Answers to the graded exercises are at the end of each one in a collapsed "hint/answer" line; try first.

## Exercises (graded easy -> hard)

**E1 (easy). Online softmax by hand.** x = [0, 2, 1]. Run the (m, d) recurrence, then give the softmax. 
*Answer:* x=0: m=0,d=1. x=2: m=2, d=1*e^-2+1=1.1353. x=1: d=1.1353+e^-1=1.5032. Probabilities [e^-2, 1, e^-1]/1.5032 = [0.0900, 0.6652, 0.2447]. (Same as the module example: softmax is invariant to order.)

**E2 (easy). Merge.** Parts (m=1,d=1) and (m=3,d=1.1353) came from two halves of a row. Merge them. 
*Answer:* m=3; d = 1*e^(1-3) + 1.1353 = 0.1353 + 1.1353 = 1.2706. (Here the first half is the single element 1 and the second half has its own max 3 and sum 1.1353; the rule just rescales each part to the common max.)

**E3 (easy). Paged address.** Block size 16, a sequence's table is [7, 3, 9]. Where is token 35? How many tokens fit before a 4th block is needed? 
*Answer:* 35//16 = 2 -> physical block 9, offset 35%16 = 3. 48 tokens fit in 3 blocks.

**E4 (medium). Flash with alpha != 1.** Scores [1, 2, 3, 0], values [10, 20, 30, 40], tile size 2. Trace (m, l, o) after each tile and give the output. 
*Answer:* Tile 1 [1,2]: m=2, l=e^-1+1=1.3679, o=0.3679*10+20=23.679. Tile 2 [3,0]: m_new=3, alpha=e^-1=0.3679; p=[1, e^-3=0.0498]; l=0.3679*1.3679+1.0498=0.5032+1.0498=1.5530; o=0.3679*23.679 + 1*30 + 0.0498*40 = 8.711+30+1.991 = 40.702. Output 40.702/1.5530 = 26.21. Direct check: weights e^([1,2,3,0]-3)=[0.1353,0.3679,1,0.0498]; sum 1.5530; weighted sum 1.353+7.358+30+1.991=40.702. OK.

**E5 (medium). Speculative acceptance.** p = [0.6, 0.3, 0.1], q = [0.2, 0.5, 0.3]. (a) acceptance probability per token; (b) residual distribution; (c) show P(out = token 1) = 0.3. 
*Answer:* (a) alpha = sum min = 0.2+0.3+0.1 = 0.6. (b) max(0,p-q) = [0.4, 0, 0], Z=0.4 (= 1 - 0.6, as proved) -> residual [1,0,0]. (c) token 1: accepted path q1*min(1,p1/q1)=0.5*0.6=0.3; rejected path adds residual(1)=0, total 0.3. ✓.

**E6 (medium). Top-p.** probs [0.4, 0.3, 0.2, 0.1], top_p 0.75, u = 0.5. Which token is sampled? 
*Answer:* cum 0.4, 0.7, 0.9 -> keep 3 tokens (0.9 >= 0.75), cum=0.9. target = 0.5*0.9 = 0.45. Running sums 0.4 (0.45 !< 0.4), 0.7 (0.45 < 0.7) -> token 1.

**E7 (medium). Scheduler.** Lengths [5, 1, 1, 1, 4], B = 2. Steps under static vs continuous batching? 
*Answer:* static: batches {5,1}->5, {1,1}->1, {4}->4 = 10. Continuous: slotA=5 for steps 1-5; slotB: 1,1,1 in steps 1-3 then 4 in steps 4-7 -> done at max(5,7)=7. (Lower bound ceil(12/2)=6, so 7 is not optimal for this FIFO order because the length-4 request starts late; admitting longest-first, order [5,4,1,1,1], finishes in 6.)

**E8 (hard). Implement.** Extend `flash_attention.cu` so one block handles 4 query rows (Br = 4) to reuse each loaded K tile in shared memory. Predict, using the traffic formula in README section 2, how K/V HBM reads change. Then verify with the CPU check. (No fixed answer: K/V traffic should drop by 4x relative to Br = 1; check yourself with `ncu` or by counting loads.)

**E9 (hard). Prove or refute.** Is it valid to apply top-p to the draft distribution q only and keep p untouched in speculative decoding? 
*Answer:* No. The proof assumes q is the distribution the draft tokens were *actually sampled from* and p is the distribution you want as output. The output always equals whatever you pass as p, regardless of q. So changing q only changes the acceptance rate. But if you want top-p-filtered target output, the filtered target distribution must be the p used in the test; passing the unfiltered p gives unfiltered samples.

**E10 (hard). MoE capacity.** T=1024 tokens, E=8, k=2, capacity factor 1.25. Capacity per expert? If one expert is chosen by 600 of the 2048 assignments, how many assignments to it are dropped? 
*Answer:* cap = 1.25*1024*2/8 = 320. Dropped = 600 - 320 = 280 (13.7% of all assignments, all from that one expert).

## Quiz (answers below)

1. Why is `exp(x - max)` used in softmax? 
2. Which quantity must be rescaled by `alpha = exp(m_old - m_new)` in flash attention: l only, o only, or both? 
3. What is the maximum internal fragmentation per sequence in paged attention with block size bs? 
4. Why can't you evict an interior node of a radix tree before its children? 
5. What does iteration-level scheduling change relative to static batching? 
6. State the speculative decoding rejection probability in terms of p and q. 
7. Why does beam search need KV-cache forking? 
8. In `L_aux = E sum f_e P_e`, what values do you get when perfectly balanced vs fully collapsed (top-1)? 
9. True/False: the `.cu` files in this module have been tested on a GPU. 
10. Why is top-K via repeated argmax acceptable but full sort is overkill for sampling?

**Quiz answers.** 1. Avoids overflow; result unchanged because the factor cancels. 2. Both. 3. bs - 1 token slots. 4. Children's KV is a continuation of the parent's; the prefix must exist for a child to be reusable. 5. Batch membership is revisited every decode step instead of once per batch. 6. Z = 1 - sum_y min(p(y), q(y)). 7. Surviving beams share/continue parent histories; copying would cost memory and bandwidth. 8. 1.0 vs about E (3.92 in the example). 9. False; they were not compiled or run by the author. 10. Only K << V candidates and one normaliser are needed: O(K V/T) versus O(V log V).
