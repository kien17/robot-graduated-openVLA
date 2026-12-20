#ifndef CALIB17_MOTION_TYPES_H
#define CALIB17_MOTION_TYPES_H

#define NUM_CH     17
#define NUM_PCA_CH 16

// Chi so khop dung trong dong tac (theo calib_17dof.json).
enum {
  J_AR_L = 0, J_AR_R = 1, J_AP_L = 2, J_AP_R = 3, J_KP_L = 4, J_KP_R = 5,
  J_HP_L = 6, J_HP_R = 7, J_SP_L = 8, J_SP_R = 9, J_EY_L = 10, J_EY_R = 11,
  J_FY_L = 12, J_FY_R = 13, J_NECK = 16
};

enum MotionKind  { MK_NONE, MK_HOME, MK_WAVE, MK_WAVE_LEFT, MK_BOW, MK_SQUAT, MK_WALK, MK_TURN };
enum MotionPhase { MP_IDLE, MP_PREP, MP_RUN, MP_SETTLE, MP_REST };

// Thoi gian nghi giua cac giai doan de servo/nguon on dinh.
#define MOTION_PREP_MIN_MS     300      // ve HOME truoc khi bat dau
#define MOTION_PREP_MAX_MS     2500
#define MOTION_SETTLE_MS       500      // giu HOME sau khi ket thuc
#define MOTION_REST_DEFAULT_MS 1500     // nghi truoc khi nhan lenh tiep theo
#define MOTION_REST_MAX_MS     10000

#endif  // CALIB17_MOTION_TYPES_H
