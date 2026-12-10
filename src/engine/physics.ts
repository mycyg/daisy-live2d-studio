import type { ParamValues, PhysicsConfig } from '../types/live2d';
import { MultiPendulumChain } from './bezierWarp';

/**
 * Commercial Live2D Physics3 Engine (54-Part Victorian Ginger Daisy Rig)
 *
 * Coupled multi-stage pendulum chains:
 * - Front crown & forehead curls chain
 * - 3-step Fluffy Side Curls chain (mid + trailing spring tips)
 * - 3-step Back Curly Hair chain
 * - High-bounce Top Curl Ahoge spring
 * - Golden Daisy Hairclip bouncy spring
 * - 2D Liquid "Eye Jelly" X/Y wobble oscillator (for glossy amber iris highlights)
 * - High-frequency Outer Eyelash Wing micro-wiggle
 * - Heavy Layered Victorian Skirt + Overskirt + Petticoat cloth pendulum
 * - 3-step Waist Orange Sash, Bow Ribbons & Golden Tassels whip pendulum
 */
export class Live2DPhysicsEngine {
  private hairFrontChain = new MultiPendulumChain([
    { length: 0.8, reaction: 0.95, damping: 6.2, stiffness: 54, scale: 1.0 },
  ]);

  private hairSideChain = new MultiPendulumChain([
    { length: 0.9, reaction: 1.0, damping: 5.4, stiffness: 48, scale: 0.85 },
    { length: 1.2, reaction: 1.15, damping: 4.3, stiffness: 38, scale: 1.15 },
  ]);

  private hairBackChain = new MultiPendulumChain([
    { length: 1.1, reaction: 0.92, damping: 5.0, stiffness: 40, scale: 0.85 },
    { length: 1.35, reaction: 1.1, damping: 4.1, stiffness: 32, scale: 1.15 },
  ]);

  private ahogeChain = new MultiPendulumChain([
    { length: 0.62, reaction: 1.48, damping: 3.5, stiffness: 70, scale: 1.18 },
  ]);

  private flowerChain = new MultiPendulumChain([
    { length: 0.58, reaction: 1.3, damping: 5.0, stiffness: 82, scale: 1.0 },
  ]);

  private eyeJellyXChain = new MultiPendulumChain([
    { length: 0.55, reaction: 1.35, damping: 4.2, stiffness: 95, scale: 1.0 },
  ]);

  private eyeJellyYChain = new MultiPendulumChain([
    { length: 0.55, reaction: 1.45, damping: 4.0, stiffness: 98, scale: 1.0 },
  ]);

  private lashWiggleChain = new MultiPendulumChain([
    { length: 0.45, reaction: 1.5, damping: 5.8, stiffness: 120, scale: 1.0 },
  ]);

  private skirtChain = new MultiPendulumChain([
    { length: 1.48, reaction: 0.96, damping: 4.2, stiffness: 31, scale: 1.08 },
  ]);

  private ribbonChain = new MultiPendulumChain([
    { length: 1.08, reaction: 1.18, damping: 3.7, stiffness: 35, scale: 0.88 },
    { length: 1.42, reaction: 1.38, damping: 3.0, stiffness: 26, scale: 1.22 },
  ]);

  private prevAngleX = 0;
  private prevAngleY = 0;
  private prevAngleZ = 0;
  private prevBodyX = 0;
  private prevBodyZ = 0;
  private prevGazeX = 0;
  private prevGazeY = 0;
  private prevEyeOpen = 1;

  private elapsed = 0;
  private blinkTimer = 2.4;
  private blinkPhase = -1;

  public reset(): void {
    this.hairFrontChain.reset();
    this.hairSideChain.reset();
    this.hairBackChain.reset();
    this.ahogeChain.reset();
    this.flowerChain.reset();
    this.eyeJellyXChain.reset();
    this.eyeJellyYChain.reset();
    this.lashWiggleChain.reset();
    this.skirtChain.reset();
    this.ribbonChain.reset();
    this.blinkPhase = -1;
    this.blinkTimer = 2.2;
  }

  public update(
    dtRaw: number,
    input: ParamValues,
    config: PhysicsConfig,
    allowAutoBlink: boolean
  ): ParamValues {
    const dt = Math.min(Math.max(dtRaw, 0.001), 0.05);
    this.elapsed += dt;

    const out: ParamValues = { ...input };

    // 1. Natural Breathing cycle
    if (config.breathEnabled) {
      const wave = 0.5 + 0.5 * Math.sin(this.elapsed * 1.82 * config.breathSpeed);
      out.ParamBreath = Math.min(1, Math.max(0, wave * Math.min(1.4, config.breathAmp)));
    }

    // 2. Amber Gem Brooch & Daisy Hairclip warm shimmer pulse
    if (config.ledPulse) {
      const pulse = 0.1 * Math.sin(this.elapsed * 2.45) + 0.035 * Math.sin(this.elapsed * 5.0);
      out.ParamBroochGlow = Math.max(0, Math.min(1.5, out.ParamBroochGlow + pulse));
    }

    // 3. Natural Asymmetric Anime Auto-Blink (occasional double-blink)
    if (config.autoBlink && allowAutoBlink) {
      if (this.blinkPhase < 0) {
        this.blinkTimer -= dt;
        if (this.blinkTimer <= 0) {
          this.blinkPhase = 0;
          const isDoubleBlink = Math.random() < 0.16;
          const jitter = 0.65 + Math.random() * 0.7;
          this.blinkTimer = isDoubleBlink ? 0.28 : Math.max(1.2, config.blinkInterval * jitter);
        }
      } else {
        const blinkDuration = 0.19;
        this.blinkPhase += dt / blinkDuration;
        if (this.blinkPhase >= 1) {
          this.blinkPhase = -1;
        } else {
          const p = this.blinkPhase;
          const closedAmount =
            p < 0.36
              ? Math.sin((p / 0.36) * (Math.PI / 2))
              : Math.cos(((p - 0.36) / 0.64) * (Math.PI / 2));
          const mult = Math.max(0, 1 - closedAmount);
          out.ParamEyeLOpen *= mult;
          out.ParamEyeROpen *= mult;
        }
      }
    }

    // 4. Multi-Stage Coupled Pendulum Physics3 Simulation
    if (config.enabled) {
      const vx = (out.ParamAngleX - this.prevAngleX) / dt;
      const vy = (out.ParamAngleY - this.prevAngleY) / dt;
      const vz = (out.ParamAngleZ - this.prevAngleZ) / dt;
      const vbx = (out.ParamBodyAngleX - this.prevBodyX) / dt;
      const vbz = (out.ParamBodyAngleZ - this.prevBodyZ) / dt;
      const vgx = (out.ParamEyeBallX - this.prevGazeX) / dt;
      const vgy = (out.ParamEyeBallY - this.prevGazeY) / dt;
      const avgEyeOpen = (out.ParamEyeLOpen + out.ParamEyeROpen) * 0.5;
      const vEyeOpen = (avgEyeOpen - this.prevEyeOpen) / dt;

      const kMult = config.hairStiffness;
      const dMult = config.hairDamping;
      const clothMult = config.clothIntensity;
      const jellyMult = config.eyeJellyIntensity;

      const breeze1 = Math.sin(this.elapsed * 1.42) * 0.045 + Math.sin(this.elapsed * 2.65) * 0.015;
      const breeze2 = Math.sin(this.elapsed * 1.18 + 0.85) * 0.052;

      const headGravityTilt = (-out.ParamAngleZ / 30) * 0.72 + (-out.ParamBodyAngleZ / 15) * 0.35;
      const hairImpulse = (-vx * 0.017 - vz * 0.025 - vbz * 0.032) * 16;

      // Front Crown Curls
      const [hf] = this.hairFrontChain.step(
        dt,
        headGravityTilt * 0.65 + breeze1 * 0.72,
        hairImpulse * 0.85,
        kMult,
        dMult
      );
      out.ParamHairFront = hf;

      // Side Curls 2-Stage Coupled Chain
      const [hs1, hs2] = this.hairSideChain.step(
        dt,
        headGravityTilt + breeze1,
        hairImpulse * 1.12,
        kMult,
        dMult
      );
      out.ParamHairSide1 = hs1;
      out.ParamHairSide2 = hs2;

      // Back Curls 2-Stage Coupled Chain
      const [hb1, hb2] = this.hairBackChain.step(
        dt,
        headGravityTilt * 0.9 - (out.ParamAngleX / 30) * 0.24 + breeze2,
        hairImpulse * 0.95,
        kMult,
        dMult
      );
      out.ParamHairBack1 = hb1;
      out.ParamHairBack2 = hb2;

      // Top Curl Ahoge spring
      const happyPerk = ((out.ParamEyeLSmile + out.ParamEyeRSmile) * 0.5) * 0.22;
      const ahogeImpulse = (-vx * 0.025 - vz * 0.038 + vy * 0.024) * 18;
      const [ahogeOut] = this.ahogeChain.step(
        dt,
        headGravityTilt * 0.85 + breeze1 * 1.65 + happyPerk,
        ahogeImpulse,
        kMult,
        dMult
      );
      out.ParamAhoge = ahogeOut;

      // Daisy Hairclip playful bounce
      const flowerImpulse = (-vy * 0.036 - vz * 0.022 + Math.abs(vx) * 0.01) * 20 * config.earBounce;
      const flowerTarget = (out.ParamBreath - 0.5) * 0.14 * config.earBounce;
      const [flowerOut] = this.flowerChain.step(dt, flowerTarget, flowerImpulse, kMult, dMult);
      out.ParamFlowerBounce = flowerOut;

      // Eye Jelly 2D Liquid Wobble
      const jellyImpulseX = (-vgx * 0.95 - vx * 0.016 - vz * 0.018) * 18 * jellyMult;
      const jellyImpulseY = (-vgy * 0.95 + vy * 0.018 + vEyeOpen * 0.55) * 18 * jellyMult;
      const [ejX] = this.eyeJellyXChain.step(dt, 0, jellyImpulseX, 1.0, 0.85);
      const [ejY] = this.eyeJellyYChain.step(dt, 0, jellyImpulseY, 1.0, 0.85);
      out.ParamEyeJellyX = ejX;
      out.ParamEyeJellyY = ejY;

      // Outer Eyelash Wing Micro-Wiggle
      const lashImpulse = (vEyeOpen * 0.72 - vz * 0.018) * 16 * jellyMult;
      const [lashOut] = this.lashWiggleChain.step(dt, 0, lashImpulse, 1.0, 1.0);
      out.ParamLashWiggle = lashOut;

      // Heavy Victorian Dress Skirt + Overskirt + Petticoat Cloth Sway
      const bodyGravityTilt = (-out.ParamBodyAngleZ / 12) * 0.88 + (-out.ParamBodyAngleX / 15) * 0.26;
      const clothImpulse = (-vbx * 0.044 - vbz * 0.058 - vx * 0.009) * 18 * clothMult;
      const [skirtOut] = this.skirtChain.step(
        dt,
        (bodyGravityTilt + breeze2 * 0.65) * clothMult,
        clothImpulse,
        kMult * 0.9,
        dMult
      );
      out.ParamSkirtSway = skirtOut;

      // Waist Orange Sash, Bows & Golden Tassels 2-Stage Whip Chain
      const [, ribTip] = this.ribbonChain.step(
        dt,
        (bodyGravityTilt * 1.18 + breeze1 * 1.3) * clothMult,
        clothImpulse * 1.35,
        kMult * 0.85,
        dMult * 0.92
      );
      out.ParamRibbonSway = ribTip;
    }

    this.prevAngleX = out.ParamAngleX;
    this.prevAngleY = out.ParamAngleY;
    this.prevAngleZ = out.ParamAngleZ;
    this.prevBodyX = out.ParamBodyAngleX;
    this.prevBodyZ = out.ParamBodyAngleZ;
    this.prevGazeX = out.ParamEyeBallX;
    this.prevGazeY = out.ParamEyeBallY;
    this.prevEyeOpen = (out.ParamEyeLOpen + out.ParamEyeROpen) * 0.5;

    return out;
  }
}
