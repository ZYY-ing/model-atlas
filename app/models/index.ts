import { createModelRegistry } from "./registry";
import { minimaxM3 } from "./minimax-m3";
import { hy4 } from "./hy4";

// Register verified model modules here. No disabled placeholder models.
export const modelRegistry = createModelRegistry([hy4, minimaxM3]);
