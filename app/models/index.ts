import { createModelRegistry } from "./registry";
import { minimaxM3 } from "./minimax-m3";
import { hy4 } from "./hy4";
import { hy4Flash } from "./hy4-flash";

// Register verified model modules here. No disabled placeholder models.
export const modelRegistry = createModelRegistry([hy4Flash, hy4, minimaxM3]);
