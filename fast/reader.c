// One persistent reader per route. Each writes only its own, page-aligned record.
#include <pthread.h>
#include <stdlib.h>
#include <stdint.h>
#include <unistd.h>
#include <errno.h>
#include <string.h>
#include <pthread/qos.h>
#define N 10

typedef struct batch batch;
typedef struct {batch *b; int slot;} job;
struct batch {
    pthread_mutex_t mu;
    pthread_cond_t begin,ready;
    pthread_t worker[N];
    job jobs[N];
    int epoch,fd,n,cut,stop,err;
    uint32_t routes[N],order[N];
    size_t bytes;
    uint8_t *buf;
};
static void *worker(void *arg) {
    job *j=arg;
    batch *b=j->b;
    int i=j->slot,last=0;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED,0);
    pthread_mutex_lock(&b->mu);
    for (;;) {
        while (!b->stop && last==b->epoch) pthread_cond_wait(&b->begin,&b->mu);
        if(b->stop) break;
        last=b->epoch;
        uint8_t *p=b->buf+i*b->bytes;
        int fd=b->fd;
        off_t off=(off_t)b->routes[i]*b->bytes;
        pthread_mutex_unlock(&b->mu);
        ssize_t got;
        do {got=pread(fd,p,b->bytes,off);} while(got<0 && errno==EINTR);
        int err=got==(ssize_t)b->bytes ? 0 : (got<0 ? errno:EIO);
        pthread_mutex_lock(&b->mu);
        if(err) b->err=err;
        b->order[b->n++]=i;
        if(b->n==b->cut || b->n==N) pthread_cond_signal(&b->ready);
    }
    pthread_mutex_unlock(&b->mu);
    return NULL;
}
static void release(batch *b, int n) {
    pthread_mutex_lock(&b->mu);
    b->stop=1; pthread_cond_broadcast(&b->begin);
    pthread_mutex_unlock(&b->mu);
    for(int i=0;i<n;i++) pthread_join(b->worker[i],NULL);
    pthread_cond_destroy(&b->begin); pthread_cond_destroy(&b->ready); pthread_mutex_destroy(&b->mu);
    free(b);
}
void finish(batch *b){release(b,N);}
batch *create_pool(size_t bytes) {
    if (bytes != 3342336 && bytes != 2752512) return NULL;
    batch *b=calloc(1,sizeof(batch));
    if(!b) return NULL;
    b->bytes=bytes;
    pthread_mutex_init(&b->mu,NULL);
    pthread_cond_init(&b->begin,NULL);pthread_cond_init(&b->ready,NULL);
    for(int i=0;i<N;i++){
        b->jobs[i]=(job){b,i};
        if(pthread_create(&b->worker[i],NULL,worker,b->jobs+i)){
            release(b,i);return NULL;
        }
    }
    return b;
}
int queue_reads(batch *b,int fd,void *buf,const uint32_t *ids,int cut) {
    if(cut<1 || cut>=N) return EINVAL;
    for(int i=0;i<N;i++) if(ids[i]>=512) return EINVAL;
    pthread_mutex_lock(&b->mu);
    b->fd=fd;b->buf=buf;b->cut=cut;b->err=0;b->n=0;
    memcpy(b->routes,ids,sizeof(b->routes));
    b->epoch++;
    pthread_cond_broadcast(&b->begin);
    pthread_mutex_unlock(&b->mu);
    return 0;
}
int first(batch *b, uint32_t *order) {
    pthread_mutex_lock(&b->mu);
    int cut=b->cut;
    while(b->n<cut) pthread_cond_wait(&b->ready,&b->mu);
    memcpy(order,b->order,cut*sizeof(uint32_t));
    int err=b->err;
    if(err) while(b->n<N) pthread_cond_wait(&b->ready,&b->mu);
    pthread_mutex_unlock(&b->mu);
    return err;
}
int rest(batch *b,uint32_t *order) {
    pthread_mutex_lock(&b->mu);
    while(b->n<N) pthread_cond_wait(&b->ready,&b->mu);
    memcpy(order,b->order,sizeof(b->order));
    int err=b->err;
    pthread_mutex_unlock(&b->mu);
    return err;
}
